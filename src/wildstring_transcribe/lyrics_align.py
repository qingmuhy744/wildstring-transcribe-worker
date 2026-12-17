"""Lyrics forced-alignment pipeline (vocal separation + dual-engine CTC alignment).

Preserves user-supplied lyrics verbatim while generating WildString-compatible
line-level and word-level timestamps (`wildstring.sidecar.lyrics.v1`), LRC,
enhanced LRC (ELRC), and drift-calibration diagnostics.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import soundfile as sf

from wildstring_transcribe.chunking import normalize_to_wav16k
from wildstring_transcribe.runtime import (
    WorkerRuntime,
    clear_device_cache,
    default_cache_dir,
    get_peak_vram_mib,
)
from wildstring_transcribe.schemas import JobCancelledError

LOGGER = logging.getLogger(__name__)

DEFAULT_W2V_ZH_MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn"
DEFAULT_MMS_FA_MODEL = "torchaudio:MMS_FA"
DEFAULT_VOCAL_SEPARATOR = "demucs"
DEFAULT_LYRICS_ALIGNER = "auto"

LYRICS_BUNDLE_SCHEMA = "wildstring.sidecar.lyrics.v1"

_LRC_TS_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_LRC_META_TAG_RE = re.compile(r"^\s*\[([a-zA-Z]{2,12})\s*:(.*)\]\s*$")
_LRC_WORD_TAG_RE = re.compile(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")

_CREDIT_RE = re.compile(
    r"^\s*("
    r"作?词|作?曲|编曲|制作人?|制作统筹|出品|监制|录音|混音|母带|和声|合声|和音|配唱|"
    r"电?吉他|木吉他|电?贝斯|贝司|爵士?鼓|鼓手?|弦乐|键盘|钢琴|笛|箫|琵琶|古筝|二胡|唢呐|打击乐|采样|合成器|"
    r"企划|统筹|发行|版权|宣发|视觉|封面|文案|演唱|原唱|翻唱|人声|声乐|"
    r"OP|SP|Lyrics?|Composed|Arranged|Producer|Produced|Mixed|Mastered|Recorded|Vocal|Music|Bass|Guitar|Drums?"
    r")[^:：]{0,48}[:：]",
    re.IGNORECASE,
)
_SECTION_RE = re.compile(
    r"^\s*[\[\(【]?\s*(hook|verse|chorus|bridge|intro|outro|pre-?chorus|interlude|solo)\s*\d*\s*[\]\)】]?\s*[:：]?\s*$",
    re.IGNORECASE,
)
_INSTRUMENTAL_NOTICE_RE = re.compile(r"^\s*(纯音乐[，,\s]*请欣赏|instrumental)\s*$", re.IGNORECASE)
_SPEAKER_PREFIX_RE = re.compile(r"^\s*(男|女|合|合唱|主唱|独唱)\s*[:：]\s*")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

ProgressCallback = Callable[[str, int, int, float], None]


@dataclass(slots=True)
class ParsedLyricLine:
    """Single parsed line from input plain text or LRC."""

    index: int
    raw_text: str
    display_text: str
    align_text: str
    is_metadata: bool
    old_time_ms: int | None = None
    translation: str | None = None
    line_id: str | None = None


@dataclass(slots=True)
class ParsedLyricsInput:
    """Structured representation of input static lyrics or existing LRC."""

    lrc_tags: dict[str, str] = field(default_factory=dict)
    metadata_lines: list[ParsedLyricLine] = field(default_factory=list)
    sung_lines: list[ParsedLyricLine] = field(default_factory=list)
    had_timestamps: bool = False


@dataclass(slots=True)
class AlignedWord:
    """Single aligned character or word span in milliseconds."""

    text: str
    start_ms: int
    end_ms: int
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
        }


@dataclass(slots=True)
class AlignedLyricLine:
    """Aligned lyric line with millisecond boundaries, optional words, and confidence."""

    text: str
    time_ms: int
    end_ms: int
    words: list[AlignedWord] = field(default_factory=list)
    confidence: float = 1.0
    low_confidence: bool = False
    old_time_ms: int | None = None
    translation: str | None = None
    line_id: str | None = None

    def to_wildstring_line(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "time_ms": int(self.time_ms),
            "end_ms": int(self.end_ms),
            "text": self.text,
        }
        if self.words:
            row["words"] = [w.to_dict() for w in self.words]
        return row


@dataclass(slots=True)
class CalibrationSummary:
    """Comparison between newly aligned timestamps and pre-existing LRC timestamps."""

    matched_lines: int
    median_offset_ms: int
    offset_iqr_ms: float
    within_150ms_ratio: float
    is_uniform_offset: bool
    recommended_strategy: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched_lines": int(self.matched_lines),
            "median_offset_ms": int(self.median_offset_ms),
            "offset_iqr_ms": round(float(self.offset_iqr_ms), 1),
            "within_150ms_ratio": round(float(self.within_150ms_ratio), 3),
            "is_uniform_offset": bool(self.is_uniform_offset),
            "recommended_strategy": self.recommended_strategy,
        }


@dataclass(slots=True)
class LyricsAlignmentMetrics:
    """Operational telemetry for a lyrics alignment run."""

    audio_duration_sec: float
    separator: str
    separator_sec: float
    aligner: str
    aligner_model: str
    align_sec: float
    elapsed_sec: float
    sung_lines: int
    metadata_lines: int
    aligned_words: int
    low_confidence_lines: int
    device: str
    peak_vram_mib: int | None = None
    audio_source: str = "local"
    downloaded_bytes: int | None = None
    vocal_cache_hit: bool = False
    stage_seconds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "audio_duration_sec": round(float(self.audio_duration_sec), 2),
            "separator": self.separator,
            "separator_sec": round(float(self.separator_sec), 2),
            "aligner": self.aligner,
            "aligner_model": self.aligner_model,
            "align_sec": round(float(self.align_sec), 2),
            "elapsed_sec": round(float(self.elapsed_sec), 2),
            "sung_lines": int(self.sung_lines),
            "metadata_lines": int(self.metadata_lines),
            "aligned_words": int(self.aligned_words),
            "low_confidence_lines": int(self.low_confidence_lines),
            "device": self.device,
            "audio_source": self.audio_source,
            "vocal_cache_hit": bool(self.vocal_cache_hit),
        }
        if self.peak_vram_mib is not None:
            out["peak_vram_mib"] = int(self.peak_vram_mib)
        if self.downloaded_bytes is not None:
            out["downloaded_bytes"] = int(self.downloaded_bytes)
        if self.stage_seconds:
            out["stage_seconds"] = {
                str(k): round(float(v), 3) for k, v in self.stage_seconds.items()
            }
        return out


@dataclass(slots=True)
class LyricsAlignmentResult:
    """Complete output of lyrics forced alignment / calibration."""

    lrc_tags: dict[str, str]
    metadata_lines: list[str]
    lines: list[AlignedLyricLine]
    metrics: LyricsAlignmentMetrics
    calibration: CalibrationSummary | None = None

    def to_wildstring_bundle(self, *, source: str = "wildstring-lyrics-align") -> dict[str, Any]:
        """Serialize into WildString's `wildstring.sidecar.lyrics.v1` contract."""
        bundle_lines: list[dict[str, Any]] = []
        for meta in self.metadata_lines:
            bundle_lines.append({"time_ms": 0, "end_ms": 0, "text": meta})
        translation_layer: list[dict[str, Any]] = []
        for line in self.lines:
            bundle_lines.append(line.to_wildstring_line())
            if line.translation:
                translation_layer.append(
                    {
                        "time_ms": int(line.time_ms),
                        "end_ms": int(line.end_ms),
                        "text": line.translation,
                    }
                )
        bundle: dict[str, Any] = {
            "schema": LYRICS_BUNDLE_SCHEMA,
            "kind": "synced" if self.lines else ("plain" if bundle_lines else "none"),
            "format": "lrc",
            "source": source,
            "lines": bundle_lines,
        }
        if translation_layer:
            bundle["layers"] = {"translation": translation_layer}
        return bundle

    def to_protocol_dict(self) -> dict[str, Any]:
        """Serialize for Worker Protocol v2 `complete` payload (`lyrics_result`)."""
        diagnostics: list[dict[str, Any]] = []
        for i, line in enumerate(self.lines):
            row: dict[str, Any] = {
                "index": i,
                "time_ms": line.time_ms,
                "end_ms": line.end_ms,
                "text": line.text,
                "confidence": round(float(line.confidence), 3),
                "low_confidence": bool(line.low_confidence),
                "old_time_ms": line.old_time_ms,
                "offset_ms": (
                    line.time_ms - line.old_time_ms if line.old_time_ms is not None else None
                ),
            }
            if line.line_id is not None:
                row["line_id"] = line.line_id
            diagnostics.append(row)
        return {
            "bundle": self.to_wildstring_bundle(),
            "lrc": export_lrc(self),
            "enhanced_lrc": export_enhanced_lrc(self),
            "line_diagnostics": diagnostics,
            "calibration": self.calibration.to_dict() if self.calibration is not None else None,
            "metrics": self.metrics.to_dict(),
        }


def _parse_lrc_timestamp_ms(minutes: str, seconds: str, frac: str | None) -> int:
    ms = (int(minutes) * 60 + int(seconds)) * 1000
    if frac:
        if len(frac) == 1:
            ms += int(frac) * 100
        elif len(frac) == 2:
            ms += int(frac) * 10
        else:
            ms += int(frac[:3])
    return ms


def _format_lrc_ts(ms: int) -> str:
    clamped = max(0, int(ms))
    total_cs = round(clamped / 10.0)
    minutes, rem_cs = divmod(total_cs, 6000)
    seconds, cs = divmod(rem_cs, 100)
    return f"{minutes:02d}:{seconds:02d}.{cs:02d}"


def is_metadata_lyric_line(
    text: str,
    *,
    line_idx: int,
    title: str | None = None,
    artists: list[str] | None = None,
) -> bool:
    """Return True if a lyric line is non-sung credits, section marker, or title header."""
    s = text.strip()
    if not s:
        return True
    if _CREDIT_RE.match(s) or _SECTION_RE.match(s) or _INSTRUMENTAL_NOTICE_RE.match(s):
        return True
    if line_idx <= 2 and " - " in s:
        low = s.lower()
        if title and title.strip() and title.strip().lower() in low:
            return True
        if artists and any(a.strip() and a.strip().lower() in low for a in artists):
            return True
    if any(
        k in s for k in ("工作室", "录音棚", "Studio", "Co-ordination", "Copyright", "版权所有")
    ):
        return True
    return False


def parse_input_lyrics(
    text: str,
    *,
    title: str | None = None,
    artists: list[str] | None = None,
    bilingual_interleaved: bool = False,
    line_ids: list[str] | None = None,
) -> ParsedLyricsInput:
    """Parse plain static lyrics or LRC text while separating metadata from sung lines.

    When `line_ids` is provided (Worker Protocol v2 server-dispatched pure sung lines),
    preserves exact input line count, order, original text, repeated choruses, and
    duplicate-timestamp lines without filtering, re-sorting, or guessing translations.
    """
    if line_ids is not None and len(line_ids) > 0:
        non_empty = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(non_empty) != len(line_ids):
            raise ValueError(
                f"lyrics_line_ids count ({len(line_ids)}) does not match lyrics_text lines ({len(non_empty)})"
            )
        had_timestamps = False
        strict_lines: list[ParsedLyricLine] = []
        for idx, (raw_line, lid) in enumerate(zip(non_empty, line_ids, strict=True)):
            first_match = _LRC_TS_RE.search(raw_line)
            old_ts: int | None = None
            if first_match is not None:
                had_timestamps = True
                old_ts = _parse_lrc_timestamp_ms(
                    first_match.group(1),
                    first_match.group(2),
                    first_match.group(3),
                )
            body = _LRC_TS_RE.sub("", raw_line)
            body = _LRC_WORD_TAG_RE.sub("", body).strip()
            align_text = _SPEAKER_PREFIX_RE.sub("", body).strip()
            strict_lines.append(
                ParsedLyricLine(
                    index=idx,
                    raw_text=raw_line,
                    display_text=body,
                    align_text=align_text,
                    is_metadata=False,
                    old_time_ms=old_ts,
                    translation=None,
                    line_id=lid,
                )
            )
        return ParsedLyricsInput(
            lrc_tags={},
            metadata_lines=[],
            sung_lines=strict_lines,
            had_timestamps=had_timestamps,
        )

    lrc_tags: dict[str, str] = {}
    raw_entries: list[tuple[int | None, str]] = []
    had_timestamps = False

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        meta_match = _LRC_META_TAG_RE.match(stripped)
        if meta_match is not None and not _LRC_TS_RE.match(stripped):
            tag_key = meta_match.group(1).strip().lower()
            tag_val = meta_match.group(2).strip()
            lrc_tags[tag_key] = tag_val
            continue

        matches = list(_LRC_TS_RE.finditer(stripped))
        if matches:
            had_timestamps = True
            body = _LRC_TS_RE.sub("", stripped)
            body = _LRC_WORD_TAG_RE.sub("", body).strip()
            if not body:
                continue
            for m in matches:
                ts_ms = _parse_lrc_timestamp_ms(m.group(1), m.group(2), m.group(3))
                raw_entries.append((ts_ms, body))
        else:
            body = _LRC_WORD_TAG_RE.sub("", stripped).strip()
            if body:
                raw_entries.append((None, body))

    # If LRC has multiple timestamps for repeated chorus lines, sort chronologically.
    if had_timestamps and all(ts is not None for ts, _ in raw_entries):
        raw_entries.sort(key=lambda item: item[0] if item[0] is not None else 0)

    eff_title = title or lrc_tags.get("ti")
    eff_artists = list(artists or [])
    if not eff_artists and lrc_tags.get("ar"):
        eff_artists = [lrc_tags["ar"]]

    metadata_lines: list[ParsedLyricLine] = []
    sung_candidates: list[ParsedLyricLine] = []

    for idx, (old_ts, body) in enumerate(raw_entries):
        if is_metadata_lyric_line(body, line_idx=idx, title=eff_title, artists=eff_artists):
            metadata_lines.append(
                ParsedLyricLine(
                    index=idx,
                    raw_text=body,
                    display_text=body,
                    align_text="",
                    is_metadata=True,
                    old_time_ms=old_ts,
                )
            )
            continue

        align_text = _SPEAKER_PREFIX_RE.sub("", body).strip()
        if not align_text or not (_CJK_RE.search(align_text) or _LATIN_WORD_RE.search(align_text)):
            metadata_lines.append(
                ParsedLyricLine(
                    index=idx,
                    raw_text=body,
                    display_text=body,
                    align_text="",
                    is_metadata=True,
                    old_time_ms=old_ts,
                )
            )
            continue

        sung_candidates.append(
            ParsedLyricLine(
                index=idx,
                raw_text=body,
                display_text=body,
                align_text=align_text,
                is_metadata=False,
                old_time_ms=old_ts,
            )
        )

    # Pair bilingual lines: either explicit interleaved flag or duplicate LRC timestamps
    sung_lines: list[ParsedLyricLine] = []
    if bilingual_interleaved:
        i = 0
        while i < len(sung_candidates):
            primary = sung_candidates[i]
            if i + 1 < len(sung_candidates):
                primary.translation = sung_candidates[i + 1].display_text
                i += 2
            else:
                i += 1
            sung_lines.append(primary)
    elif had_timestamps:
        # In LRC, identical timestamps on adjacent lines usually represent original + translation.
        for cand in sung_candidates:
            if (
                sung_lines
                and cand.old_time_ms is not None
                and sung_lines[-1].old_time_ms == cand.old_time_ms
                and sung_lines[-1].translation is None
                and cand.display_text != sung_lines[-1].display_text
            ):
                sung_lines[-1].translation = cand.display_text
            else:
                sung_lines.append(cand)
    else:
        sung_lines = sung_candidates

    return ParsedLyricsInput(
        lrc_tags=lrc_tags,
        metadata_lines=metadata_lines,
        sung_lines=sung_lines,
        had_timestamps=had_timestamps,
    )


def detect_lyric_language(lines: list[ParsedLyricLine]) -> str:
    """Classify lyrics as 'zh' (Mandarin Hanzi dominant) or 'multilingual'."""
    cjk_count = 0
    latin_count = 0
    for line in lines:
        cjk_count += len(_CJK_RE.findall(line.align_text))
        latin_count += sum(len(m.group(0)) for m in _LATIN_WORD_RE.finditer(line.align_text))
    total = cjk_count + latin_count
    if total == 0:
        return "multilingual"
    return "zh" if (cjk_count / total) >= 0.35 else "multilingual"


def compute_calibration_summary(lines: list[AlignedLyricLine]) -> CalibrationSummary | None:
    """Compare aligned timestamps against pre-existing LRC timestamps to detect uniform drift."""
    diffs = [
        float(line.time_ms - line.old_time_ms)
        for line in lines
        if line.old_time_ms is not None and not line.low_confidence
    ]
    if len(diffs) < 3:
        return None
    arr = np.array(diffs, dtype=np.float64)
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25, 75])
    iqr = float(q75 - q25)
    within = float(np.mean(np.abs(arr - med) <= 150.0))
    is_uniform = within >= 0.8 and iqr <= 250.0
    return CalibrationSummary(
        matched_lines=len(diffs),
        median_offset_ms=int(round(med)),
        offset_iqr_ms=iqr,
        within_150ms_ratio=within,
        is_uniform_offset=is_uniform,
        recommended_strategy="global_offset" if is_uniform else "realign",
    )


def export_lrc(result: LyricsAlignmentResult, *, insert_gap_clear_ms: int = 8000) -> str:
    """Export aligned lyrics to standard line-level LRC format."""
    out: list[str] = []
    for key in ("ti", "ar", "al", "by"):
        if key in result.lrc_tags:
            out.append(f"[{key}:{result.lrc_tags[key]}]")
    for meta in result.metadata_lines:
        out.append(f"[00:00.00]{meta}")

    for i, line in enumerate(result.lines):
        out.append(f"[{_format_lrc_ts(line.time_ms)}]{line.text}")
        if line.translation:
            out.append(f"[{_format_lrc_ts(line.time_ms)}]{line.translation}")
        if insert_gap_clear_ms > 0 and i + 1 < len(result.lines):
            gap_ms = result.lines[i + 1].time_ms - line.end_ms
            if gap_ms >= insert_gap_clear_ms and line.end_ms > line.time_ms:
                out.append(f"[{_format_lrc_ts(line.end_ms + 250)}]")
    return "\n".join(out) + "\n"


def export_enhanced_lrc(result: LyricsAlignmentResult) -> str:
    """Export aligned lyrics to Enhanced LRC (word-level `<mm:ss.xx>` tags)."""
    out: list[str] = []
    for key in ("ti", "ar", "al", "by"):
        if key in result.lrc_tags:
            out.append(f"[{key}:{result.lrc_tags[key]}]")
    for meta in result.metadata_lines:
        out.append(f"[00:00.00]{meta}")

    for line in result.lines:
        if line.words:
            parts = "".join(f"<{_format_lrc_ts(w.start_ms)}>{w.text}" for w in line.words)
            out.append(f"[{_format_lrc_ts(line.time_ms)}]{parts}")
        else:
            out.append(f"[{_format_lrc_ts(line.time_ms)}]{line.text}")
        if line.translation:
            out.append(f"[{_format_lrc_ts(line.time_ms)}]{line.translation}")
    return "\n".join(out) + "\n"


def _enforce_monotonic_lines(
    lines: list[AlignedLyricLine],
    *,
    duration_ms: int,
    lead_ms: int = 0,
) -> list[AlignedLyricLine]:
    """Apply optional lead-in offset and guarantee WildString-valid monotonic millisecond bounds."""
    prev_start = 0
    clamped_max = max(0, int(duration_ms))
    lead = max(0, int(lead_ms))

    for line in lines:
        shifted_start = max(prev_start, min(clamped_max, line.time_ms - lead))
        shifted_end = max(shifted_start, min(clamped_max, line.end_ms - lead))
        line.time_ms = shifted_start
        line.end_ms = shifted_end

        prev_w_start = shifted_start
        for w in line.words:
            ws = max(prev_w_start, min(shifted_end, w.start_ms - lead))
            we = max(ws, min(shifted_end, w.end_ms - lead))
            w.start_ms = ws
            w.end_ms = we
            prev_w_start = ws
        prev_start = shifted_start
    return lines


@runtime_checkable
class VocalSeparator(Protocol):
    """Pluggable vocal separation interface."""

    separator_id: str

    def separate_vocals(self, audio_path: Path, out_wav16k: Path, work_dir: Path) -> Path:
        raise NotImplementedError

    def unload(self) -> None:
        raise NotImplementedError


@runtime_checkable
class LyricsAlignerBackend(Protocol):
    """Pluggable forced-alignment acoustic backend."""

    aligner_id: str

    def align(
        self,
        wav16k_path: Path,
        lines: list[ParsedLyricLine],
        *,
        language_hint: str | None = None,
    ) -> tuple[list[AlignedLyricLine], str]:
        raise NotImplementedError

    def unload(self) -> None:
        raise NotImplementedError


class NoneVocalSeparator:
    """Pass-through separator that only normalizes the mix to 16 kHz mono WAV."""

    separator_id = "none"

    def separate_vocals(self, audio_path: Path, out_wav16k: Path, work_dir: Path) -> Path:
        _ = work_dir
        wav, _ = normalize_to_wav16k(audio_path, out_wav16k)
        return wav

    def unload(self) -> None:
        return None


class VocalStemCache:
    """Bounded short-term disk cache for separated 16 kHz vocal stems keyed by audio + model."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        max_entries: int = 8,
        ttl_sec: float = 3600.0,
    ) -> None:
        self.cache_dir = (
            Path(cache_dir) if cache_dir is not None else default_cache_dir() / "vocal_stems"
        )
        self.max_entries = max(1, int(max_entries))
        self.ttl_sec = max(60.0, float(ttl_sec))
        self._lock = threading.Lock()

    def make_key(
        self,
        audio_sha256: str,
        *,
        separator_id: str,
        model_name: str,
        sample_rate: int = 16000,
    ) -> str:
        raw = f"{audio_sha256.strip().lower()}|{separator_id}|{model_name}|{sample_rate}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def get(self, key: str, dest_path: Path) -> Path | None:
        with self._lock:
            cached = self.cache_dir / f"{key}.wav"
            if not cached.is_file():
                return None
            try:
                age = time.time() - cached.stat().st_mtime
                if age > self.ttl_sec:
                    cached.unlink(missing_ok=True)
                    return None
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached, dest_path)
                os.utime(cached, None)
                return dest_path
            except OSError:
                return None

    def put(self, key: str, src_wav: Path) -> None:
        if not src_wav.is_file():
            return
        with self._lock:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            dest = self.cache_dir / f"{key}.wav"
            tmp = self.cache_dir / f"{key}.wav.tmp"
            try:
                shutil.copy2(src_wav, tmp)
                os.replace(tmp, dest)
            except OSError:
                tmp.unlink(missing_ok=True)
                return
            self._evict_locked()

    def _evict_locked(self) -> None:
        now = time.time()
        entries: list[tuple[float, Path]] = []
        for path in self.cache_dir.glob("*.wav"):
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if (now - mtime) > self.ttl_sec:
                path.unlink(missing_ok=True)
            else:
                entries.append((mtime, path))
        if len(entries) <= self.max_entries:
            return
        entries.sort(key=lambda item: item[0])
        for _, victim in entries[: len(entries) - self.max_entries]:
            victim.unlink(missing_ok=True)


class DemucsVocalSeparator:
    """In-process reusable Demucs (`htdemucs`) GPU/CPU two-stem vocal separator."""

    separator_id = "demucs"

    def __init__(self, *, model_name: str = "htdemucs", device: str = "auto") -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None
        self._torch: Any = None
        self._demucs_device: str | None = None
        self.last_load_sec: float = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _resolve_demucs_device(self) -> str:
        if self.device.startswith("cuda"):
            return self.device
        if self.device == "mps":
            return "mps"
        return "cpu"

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        try:
            import torch
            from demucs.pretrained import get_model
        except ImportError:
            return False
        started = time.monotonic()
        demucs_dev = self._resolve_demucs_device()
        model = get_model(self.model_name)
        model.to(demucs_dev)
        model.eval()
        self._model = model
        self._torch = torch
        self._demucs_device = demucs_dev
        self.last_load_sec = time.monotonic() - started
        LOGGER.info(
            "Loaded Demucs model %s in-process on %s in %.1fs",
            self.model_name,
            demucs_dev,
            self.last_load_sec,
        )
        return True

    def separate_vocals(self, audio_path: Path, out_wav16k: Path, work_dir: Path) -> Path:
        demucs_dir = work_dir / "demucs"
        demucs_dir.mkdir(parents=True, exist_ok=True)
        in_wav = demucs_dir / "input_44k.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-i",
                str(audio_path),
                "-ac",
                "2",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(in_wav),
            ],
            check=True,
        )
        if self._ensure_loaded():
            return self._separate_in_process(in_wav, out_wav16k, demucs_dir)
        return self._separate_subprocess(in_wav, out_wav16k, demucs_dir)

    def _separate_in_process(self, in_wav: Path, out_wav16k: Path, demucs_dir: Path) -> Path:
        from demucs.apply import apply_model

        torch = self._torch
        model = self._model
        demucs_dev = self._demucs_device or "cpu"

        waveform_np, sr = sf.read(str(in_wav), dtype="float32", always_2d=True)
        _ = sr
        mix = torch.from_numpy(waveform_np.T).unsqueeze(0).to(demucs_dev)
        try:
            with torch.inference_mode():
                sources = apply_model(
                    model,
                    mix,
                    shifts=1,
                    split=True,
                    overlap=0.25,
                    progress=False,
                    device=demucs_dev,
                )
            vocals_idx = (
                model.sources.index("vocals")
                if hasattr(model, "sources") and "vocals" in model.sources
                else -1
            )
            vocals_tensor = sources[0, vocals_idx].detach().cpu().numpy().T
        finally:
            del mix
            clear_device_cache(demucs_dev, torch_module=torch)

        vocals_44k = demucs_dir / "vocals_44k.wav"
        sf.write(
            str(vocals_44k),
            vocals_tensor,
            int(getattr(model, "samplerate", 44100)),
            subtype="PCM_16",
        )
        wav16k, _ = normalize_to_wav16k(vocals_44k, out_wav16k)
        return wav16k

    def _separate_subprocess(self, in_wav: Path, out_wav16k: Path, demucs_dir: Path) -> Path:
        demucs_device = (
            "cuda" if self.device.startswith("cuda") else ("mps" if self.device == "mps" else "cpu")
        )
        cmd = [
            sys.executable,
            "-m",
            "demucs.separate",
            "-n",
            self.model_name,
            "--two-stems",
            "vocals",
            "-d",
            demucs_device,
            "-o",
            str(demucs_dir),
            str(in_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Demucs vocal separation failed (exit {proc.returncode}): {proc.stderr[-500:]}"
            )
        vocals_wav = demucs_dir / self.model_name / in_wav.stem / "vocals.wav"
        if not vocals_wav.is_file():
            raise RuntimeError(f"Demucs did not produce vocals stem at {vocals_wav}")
        wav16k, _ = normalize_to_wav16k(vocals_wav, out_wav16k)
        return wav16k

    def unload(self) -> None:
        torch = self._torch
        dev = self._demucs_device or self.device
        self._model = None
        self._demucs_device = None
        gc.collect()
        clear_device_cache(dev, torch_module=torch)


def _chunked_ctc_log_probs(
    audio: np.ndarray,
    forward_fn: Callable[[np.ndarray], Any],
    *,
    sr: int = 16000,
    chunk_sec: float = 30.0,
    context_sec: float = 2.0,
) -> tuple[Any, float]:
    """Compute CTC log-probs in bounded 30s chunks with 2s context to bound VRAM <2 GB."""
    import torch

    total_samples = len(audio)
    duration_sec = total_samples / float(sr)
    chunk_samples = int(chunk_sec * sr)
    ctx_samples = int(context_sec * sr)

    pieces: list[Any] = []
    pos = 0
    while pos < total_samples:
        core_end = min(total_samples, pos + chunk_samples)
        win_start = max(0, pos - ctx_samples)
        win_end = min(total_samples, core_end + ctx_samples)
        seg = np.ascontiguousarray(audio[win_start:win_end], dtype=np.float32)
        lp = forward_fn(seg)
        t_win = int(lp.shape[1])
        win_len = max(1, win_end - win_start)
        f_start = int(round((pos - win_start) / win_len * t_win))
        f_end = int(round((core_end - win_start) / win_len * t_win))
        f_end = max(f_start + 1, min(t_win, f_end))
        pieces.append(lp[:, f_start:f_end, :])
        pos = core_end

    full_lp = torch.cat(pieces, dim=1)
    frame_sec = duration_sec / float(full_lp.shape[1])
    return full_lp, frame_sec


def _load_mono_16k(wav16k_path: Path) -> np.ndarray:
    audio, sr = sf.read(str(wav16k_path), dtype="float32")
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz WAV for forced alignment, got {sr} Hz")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1, dtype=np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _finalize_line_spans(
    lines: list[ParsedLyricLine],
    raw_line_words: list[list[AlignedWord]],
    *,
    low_confidence_threshold: float = 0.35,
) -> list[AlignedLyricLine]:
    aligned: list[AlignedLyricLine] = []
    last_ms = 0
    for idx, parsed in enumerate(lines):
        words = raw_line_words[idx]
        if words:
            start_ms = words[0].start_ms
            end_ms = max(start_ms, words[-1].end_ms)
            conf = float(np.mean([w.confidence for w in words]))
            last_ms = end_ms
        else:
            start_ms = last_ms
            end_ms = last_ms
            conf = 0.0
        aligned.append(
            AlignedLyricLine(
                text=parsed.display_text,
                time_ms=start_ms,
                end_ms=end_ms,
                words=words,
                confidence=conf,
                low_confidence=conf < low_confidence_threshold,
                old_time_ms=parsed.old_time_ms,
                translation=parsed.translation,
                line_id=parsed.line_id,
            )
        )
    return aligned


def _interpolate_oov_line_words(
    line_slots: list[tuple[str, AlignedWord | None]],
) -> list[AlignedWord]:
    """Preserve OOV characters by interpolating their timestamps between aligned neighbors."""
    if not line_slots:
        return []
    aligned_indices = [i for i, (_, w) in enumerate(line_slots) if w is not None]
    if not aligned_indices:
        return []

    out: list[AlignedWord] = []
    total = len(line_slots)
    for i, (surface, word) in enumerate(line_slots):
        if word is not None:
            out.append(word)
            continue
        prev_idx = next((idx for idx in reversed(aligned_indices) if idx < i), None)
        next_idx = next((idx for idx in aligned_indices if idx > i), None)
        if prev_idx is not None and next_idx is not None:
            prev_w = line_slots[prev_idx][1]
            next_w = line_slots[next_idx][1]
            assert prev_w is not None and next_w is not None
            gap_slots = next_idx - prev_idx
            step = i - prev_idx
            span_start = prev_w.end_ms
            span_end = max(span_start, next_w.start_ms)
            est_start = int(round(span_start + (span_end - span_start) * (step - 1) / gap_slots))
            est_end = int(round(span_start + (span_end - span_start) * step / gap_slots))
            conf = min(prev_w.confidence, next_w.confidence)
        elif prev_idx is not None:
            prev_w = line_slots[prev_idx][1]
            assert prev_w is not None
            est_start = prev_w.end_ms
            est_end = prev_w.end_ms
            conf = prev_w.confidence
        else:
            assert next_idx is not None
            next_w = line_slots[next_idx][1]
            assert next_w is not None
            est_start = next_w.start_ms
            est_end = next_w.start_ms
            conf = next_w.confidence
        _ = total
        out.append(
            AlignedWord(
                text=surface,
                start_ms=est_start,
                end_ms=max(est_start, est_end),
                confidence=conf,
            )
        )
    return out


class Wav2Vec2ZhAligner:
    """Native Mandarin Hanzi CTC aligner (`wav2vec2-large-xlsr-53-chinese-zh-cn`)."""

    aligner_id = "w2v-zh"

    def __init__(
        self,
        *,
        model_source: str = DEFAULT_W2V_ZH_MODEL,
        device: str = "cpu",
        revision: str | None = None,
    ) -> None:
        self.model_source = model_source
        self.device = device
        self.revision = revision
        self._model: Any = None
        self._processor: Any = None
        self._torch: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        started = time.monotonic()
        processor = AutoProcessor.from_pretrained(self.model_source, revision=self.revision)
        model = (
            AutoModelForCTC.from_pretrained(self.model_source, revision=self.revision)
            .to(self.device)
            .eval()
        )
        self._processor = processor
        self._model = model
        self._torch = torch
        LOGGER.info(
            "Loaded Chinese CTC aligner %s on %s in %.1fs",
            self.model_source,
            self.device,
            time.monotonic() - started,
        )

    def align(
        self,
        wav16k_path: Path,
        lines: list[ParsedLyricLine],
        *,
        language_hint: str | None = None,
    ) -> tuple[list[AlignedLyricLine], str]:
        _ = language_hint
        self._ensure_loaded()
        import torchaudio

        torch = self._torch
        vocab: dict[str, int] = self._processor.tokenizer.get_vocab()
        blank_id = int(self._processor.tokenizer.pad_token_id)

        token_ids: list[int] = []
        # Track every CJK/Latin unit slot per line so OOV chars (e.g. rare Hanzi) are never dropped.
        line_slot_surfaces: list[list[str]] = [[] for _ in lines]
        units: list[tuple[int, int, int]] = []  # (line_idx, slot_idx, token_pos)
        for li, line in enumerate(lines):
            for ch in line.align_text:
                if _CJK_RE.match(ch):
                    slot_idx = len(line_slot_surfaces[li])
                    line_slot_surfaces[li].append(ch)
                    if ch in vocab:
                        pos = len(token_ids)
                        token_ids.append(vocab[ch])
                        units.append((li, slot_idx, pos))

        if not token_ids:
            return _finalize_line_spans(
                lines, [[] for _ in lines], low_confidence_threshold=0.05
            ), self.model_source

        audio = _load_mono_16k(wav16k_path)
        use_cuda_amp = self.device.startswith("cuda")

        def _fwd(seg: np.ndarray) -> Any:
            inputs = self._processor(seg, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                if use_cuda_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = self._model(inputs.input_values.to(self.device)).logits
                else:
                    logits = self._model(inputs.input_values.to(self.device)).logits
                return torch.log_softmax(logits.float(), dim=-1).cpu()

        log_probs, frame_sec = _chunked_ctc_log_probs(audio, _fwd)
        targets = torch.tensor([token_ids], dtype=torch.int32)
        aligned_tokens, scores = torchaudio.functional.forced_align(
            log_probs, targets, blank=blank_id
        )
        spans = torchaudio.functional.merge_tokens(aligned_tokens[0], scores[0].exp())

        slot_words: list[list[tuple[str, AlignedWord | None]]] = [
            [(surf, None) for surf in surfs] for surfs in line_slot_surfaces
        ]
        for li, slot_idx, tok_idx in units:
            sp = spans[tok_idx]
            surface = line_slot_surfaces[li][slot_idx]
            slot_words[li][slot_idx] = (
                surface,
                AlignedWord(
                    text=surface,
                    start_ms=int(round(sp.start * frame_sec * 1000.0)),
                    end_ms=int(round(sp.end * frame_sec * 1000.0)),
                    confidence=float(sp.score),
                ),
            )
        raw_line_words = [_interpolate_oov_line_words(slots) for slots in slot_words]
        return _finalize_line_spans(
            lines, raw_line_words, low_confidence_threshold=0.05
        ), self.model_source

    def unload(self) -> None:
        torch = self._torch
        self._model = None
        self._processor = None
        gc.collect()
        clear_device_cache(self.device, torch_module=torch)


class MmsFaAligner:
    """Multilingual Meta MMS-FA CTC aligner (`torchaudio.pipelines.MMS_FA`)."""

    aligner_id = "mms-fa"

    def __init__(self, *, device: str = "cpu") -> None:
        self.device = device
        self._model: Any = None
        self._vocab: dict[str, int] | None = None
        self._torch: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._vocab is not None:
            return
        import torch
        import torchaudio

        started = time.monotonic()
        bundle = torchaudio.pipelines.MMS_FA
        self._model = bundle.get_model().to(self.device).eval()
        self._vocab = bundle.get_dict()
        self._torch = torch
        LOGGER.info(
            "Loaded multilingual MMS-FA aligner on %s in %.1fs",
            self.device,
            time.monotonic() - started,
        )

    def _tokenize(
        self,
        lines: list[ParsedLyricLine],
        vocab: dict[str, int],
    ) -> tuple[list[int], list[tuple[int, str, int, int]]]:
        lazy_pinyin_fn: Any = None
        style_normal: Any = None
        try:
            from pypinyin import Style, lazy_pinyin

            lazy_pinyin_fn = lazy_pinyin
            style_normal = Style.NORMAL
        except ImportError:
            # Optional for non-CJK tracks; CJK tracks route to w2v-zh by default.
            LOGGER.debug("pypinyin not installed; CJK characters skipped in MMS-FA tokenizer")

        token_ids: list[int] = []
        units: list[tuple[int, str, int, int]] = []
        for li, line in enumerate(lines):
            text = line.align_text
            pos = 0
            while pos < len(text):
                ch = text[pos]
                if _CJK_RE.match(ch):
                    if lazy_pinyin_fn is not None:
                        py = lazy_pinyin_fn(ch, style=style_normal, errors="ignore")
                        rom = "".join(c for c in (py[0] if py else "") if c.isalpha()).lower()
                        start_tok = len(token_ids)
                        for c in rom:
                            if c in vocab:
                                token_ids.append(vocab[c])
                        if len(token_ids) > start_tok:
                            units.append((li, ch, start_tok, len(token_ids)))
                    pos += 1
                elif ch.isascii() and ch.isalpha():
                    m = _LATIN_WORD_RE.match(text, pos)
                    if m is None:
                        pos += 1
                        continue
                    word = m.group(0)
                    start_tok = len(token_ids)
                    for c in word.lower():
                        if c in vocab:
                            token_ids.append(vocab[c])
                    if len(token_ids) > start_tok:
                        units.append((li, word, start_tok, len(token_ids)))
                    pos = m.end()
                else:
                    pos += 1
        return token_ids, units

    def align(
        self,
        wav16k_path: Path,
        lines: list[ParsedLyricLine],
        *,
        language_hint: str | None = None,
    ) -> tuple[list[AlignedLyricLine], str]:
        _ = language_hint
        self._ensure_loaded()
        import torchaudio

        torch = self._torch
        assert self._vocab is not None
        token_ids, units = self._tokenize(lines, self._vocab)
        if not token_ids:
            return _finalize_line_spans(lines, [[] for _ in lines]), DEFAULT_MMS_FA_MODEL

        audio = _load_mono_16k(wav16k_path)
        use_cuda_amp = self.device.startswith("cuda")

        def _fwd(seg: np.ndarray) -> Any:
            wave = torch.from_numpy(seg).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                if use_cuda_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        emission, _ = self._model(wave)
                else:
                    emission, _ = self._model(wave)
                return torch.log_softmax(emission.float(), dim=-1).cpu()

        log_probs, frame_sec = _chunked_ctc_log_probs(audio, _fwd)
        targets = torch.tensor([token_ids], dtype=torch.int32)
        aligned_tokens, scores = torchaudio.functional.forced_align(log_probs, targets, blank=0)
        spans = torchaudio.functional.merge_tokens(aligned_tokens[0], scores[0].exp())

        raw_line_words: list[list[AlignedWord]] = [[] for _ in lines]
        for li, surface, start_tok, end_tok in units:
            first_sp = spans[start_tok]
            last_sp = spans[end_tok - 1]
            score = float(np.mean([spans[k].score for k in range(start_tok, end_tok)]))
            raw_line_words[li].append(
                AlignedWord(
                    text=surface,
                    start_ms=int(round(first_sp.start * frame_sec * 1000.0)),
                    end_ms=int(round(last_sp.end * frame_sec * 1000.0)),
                    confidence=score,
                )
            )
        return _finalize_line_spans(
            lines, raw_line_words, low_confidence_threshold=0.25
        ), DEFAULT_MMS_FA_MODEL

    def unload(self) -> None:
        torch = self._torch
        self._model = None
        self._vocab = None
        gc.collect()
        clear_device_cache(self.device, torch_module=torch)


class AutoLyricsAligner:
    """Auto-routing aligner: Mandarin Hanzi -> w2v-zh, English/multilingual -> mms-fa."""

    aligner_id = "auto"

    def __init__(self, *, device: str = "cpu", zh_model: str = DEFAULT_W2V_ZH_MODEL) -> None:
        self.device = device
        self._zh = Wav2Vec2ZhAligner(model_source=zh_model, device=device)
        self._mms = MmsFaAligner(device=device)

    def align(
        self,
        wav16k_path: Path,
        lines: list[ParsedLyricLine],
        *,
        language_hint: str | None = None,
    ) -> tuple[list[AlignedLyricLine], str]:
        hint = (language_hint or "").strip().lower()
        if hint in {"zh", "zh-cn", "zh-tw", "cmn", "chinese"}:
            route = "zh"
        elif hint and hint != "auto":
            route = "multilingual"
        else:
            route = detect_lyric_language(lines)
        LOGGER.info("Auto lyrics aligner routed %d line(s) to %s", len(lines), route)
        if route == "zh":
            return self._zh.align(wav16k_path, lines, language_hint=language_hint)
        return self._mms.align(wav16k_path, lines, language_hint=language_hint)

    def unload(self) -> None:
        self._zh.unload()
        self._mms.unload()


def create_vocal_separator(
    name: str = DEFAULT_VOCAL_SEPARATOR, *, device: str = "cpu"
) -> VocalSeparator:
    key = (name or DEFAULT_VOCAL_SEPARATOR).strip().lower()
    if key == "none":
        return NoneVocalSeparator()
    if key == "demucs":
        return DemucsVocalSeparator(device=device)
    raise ValueError(f"Unsupported vocal separator {name!r}; choose from demucs, none")


def create_lyrics_aligner(
    name: str = DEFAULT_LYRICS_ALIGNER,
    *,
    device: str = "cpu",
    zh_model: str = DEFAULT_W2V_ZH_MODEL,
) -> LyricsAlignerBackend:
    key = (name or DEFAULT_LYRICS_ALIGNER).strip().lower()
    if key == "auto":
        return AutoLyricsAligner(device=device, zh_model=zh_model)
    if key in {"w2v-zh", "wav2vec2-zh"}:
        return Wav2Vec2ZhAligner(model_source=zh_model, device=device)
    if key in {"mms-fa", "mms"}:
        return MmsFaAligner(device=device)
    raise ValueError(f"Unsupported lyrics aligner {name!r}; choose from auto, w2v-zh, mms-fa")


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def run_lyrics_alignment_pipeline(
    audio_path: Path,
    lyrics_text: str,
    runtime: WorkerRuntime,
    *,
    separator: VocalSeparator | None = None,
    aligner: LyricsAlignerBackend | None = None,
    title: str | None = None,
    artists: list[str] | None = None,
    language: str | None = None,
    bilingual_interleaved: bool = False,
    line_ids: list[str] | None = None,
    lyrics_mode: str = "align",
    lead_ms: int = 0,
    work_dir: Path | None = None,
    keep_temp: bool = False,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    audio_source: str = "local",
    downloaded_bytes: int | None = None,
    audio_sha256: str | None = None,
    vocal_cache: VocalStemCache | None = None,
    initial_stage_seconds: dict[str, float] | None = None,
) -> LyricsAlignmentResult:
    """Run vocal separation (with optional stem cache) + CTC forced alignment."""
    started = time.monotonic()
    auto_temp = work_dir is None
    run_dir = (
        Path(tempfile.mkdtemp(prefix="wildstring-lyrics-align-"))
        if work_dir is None
        else Path(work_dir)
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    eff_separator = separator or create_vocal_separator(
        DEFAULT_VOCAL_SEPARATOR, device=runtime.device
    )
    eff_aligner = aligner or create_lyrics_aligner(DEFAULT_LYRICS_ALIGNER, device=runtime.device)
    stage_seconds: dict[str, float] = {
        str(k): round(float(v), 3) for k, v in (initial_stage_seconds or {}).items()
    }

    def _emit(stage: str, step: int, total: int) -> None:
        if progress_callback is not None:
            progress_callback(stage, step, total, time.monotonic() - started)

    try:
        parsed = parse_input_lyrics(
            lyrics_text,
            title=title,
            artists=artists,
            bilingual_interleaved=bilingual_interleaved,
            line_ids=line_ids,
        )
        if not parsed.sung_lines:
            raise ValueError("Input lyrics contain no alignable sung lines")

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Lyrics alignment cancelled before vocal separation")

        _emit("separating", 0, 2)
        sep_started = time.monotonic()
        vocals_target = run_dir / "vocals_16k.wav"
        vocal_cache_hit = False
        cache_key: str | None = None
        if vocal_cache is not None and eff_separator.separator_id != "none":
            eff_sha = audio_sha256 or _compute_file_sha256(audio_path)
            sep_model = str(getattr(eff_separator, "model_name", eff_separator.separator_id))
            cache_key = vocal_cache.make_key(
                eff_sha,
                separator_id=eff_separator.separator_id,
                model_name=sep_model,
                sample_rate=16000,
            )
            cached_wav = vocal_cache.get(cache_key, vocals_target)
            if cached_wav is not None:
                vocals_wav16k = cached_wav
                vocal_cache_hit = True
                LOGGER.info("Reused cached vocal stem (%s) for %s", cache_key[:10], audio_path.name)

        if not vocal_cache_hit:
            vocals_wav16k = eff_separator.separate_vocals(
                audio_path,
                vocals_target,
                run_dir,
            )
            if vocal_cache is not None and cache_key is not None:
                vocal_cache.put(cache_key, vocals_wav16k)

        sep_sec = time.monotonic() - sep_started
        stage_seconds["separating"] = round(sep_sec, 3)
        info = sf.info(str(vocals_wav16k))
        duration_sec = float(info.duration)
        LOGGER.info(
            "Vocal separation (%s, cache_hit=%s) finished in %.1fs (duration=%.1fs)",
            eff_separator.separator_id,
            vocal_cache_hit,
            sep_sec,
            duration_sec,
        )

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Lyrics alignment cancelled before forced alignment")

        _emit("aligning", 1, 2)
        align_started = time.monotonic()
        aligned_lines, aligner_model = eff_aligner.align(
            vocals_wav16k,
            parsed.sung_lines,
            language_hint=language,
        )
        align_sec = time.monotonic() - align_started
        stage_seconds["aligning"] = round(align_sec, 3)

        duration_ms = int(round(duration_sec * 1000.0))
        aligned_lines = _enforce_monotonic_lines(
            aligned_lines,
            duration_ms=duration_ms,
            lead_ms=lead_ms,
        )
        calibration = (
            compute_calibration_summary(aligned_lines)
            if (parsed.had_timestamps or lyrics_mode == "calibrate")
            else None
        )
        _emit("aligning", 2, 2)

        total_words = sum(len(line.words) for line in aligned_lines)
        low_conf = sum(1 for line in aligned_lines if line.low_confidence)
        metrics = LyricsAlignmentMetrics(
            audio_duration_sec=duration_sec,
            separator=eff_separator.separator_id,
            separator_sec=sep_sec,
            aligner=eff_aligner.aligner_id,
            aligner_model=aligner_model,
            align_sec=align_sec,
            elapsed_sec=time.monotonic() - started,
            sung_lines=len(aligned_lines),
            metadata_lines=len(parsed.metadata_lines),
            aligned_words=total_words,
            low_confidence_lines=low_conf,
            device=runtime.device,
            peak_vram_mib=get_peak_vram_mib(runtime.device),
            audio_source=audio_source,
            downloaded_bytes=downloaded_bytes,
            vocal_cache_hit=vocal_cache_hit,
            stage_seconds=stage_seconds,
        )
        LOGGER.info(
            "Lyrics alignment finished in %.1fs (lines=%d, words=%d, low_conf=%d, model=%s)",
            metrics.elapsed_sec,
            metrics.sung_lines,
            metrics.aligned_words,
            metrics.low_confidence_lines,
            aligner_model,
        )
        return LyricsAlignmentResult(
            lrc_tags=parsed.lrc_tags,
            metadata_lines=[m.display_text for m in parsed.metadata_lines],
            lines=aligned_lines,
            metrics=metrics,
            calibration=calibration,
        )
    finally:
        if auto_temp and not keep_temp:
            shutil_rmtree_safe(run_dir)


def shutil_rmtree_safe(path: Path) -> None:
    import shutil

    shutil.rmtree(path, ignore_errors=True)
