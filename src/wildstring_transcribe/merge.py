"""Seam merging and overlap deduplication across chunked transcriptions."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from wildstring_transcribe.schemas import ChunkPlan, TranscriptSegment

_PUNCT_SPACE_RE = re.compile(
    r"[\s\.,!?;:'\"`~@#$%^&*()_+=\-\[\]{}<>/\\|，。！？；：、‘’“”（）【】《》—…·]+"
)


def normalize_for_match(text: str) -> str:
    """Normalize text for seam duplicate comparison."""
    return _PUNCT_SPACE_RE.sub("", text).lower()


def _max_edge_overlap(a: str, b: str, min_overlap: int = 8) -> int:
    limit = min(len(a), len(b))
    for k in range(limit, min_overlap - 1, -1):
        if a.endswith(b[:k]) or b.endswith(a[:k]):
            return k
    return 0


def texts_are_duplicate(a: str, b: str) -> bool:
    """Return True if two adjacent-chunk seam segments repeat the same utterance."""
    na = normalize_for_match(a)
    nb = normalize_for_match(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    shorter = min(len(na), len(nb))
    if shorter >= 4 and (na in nb or nb in na):
        return True
    if SequenceMatcher(None, na, nb).ratio() >= 0.65:
        return True
    edge = _max_edge_overlap(na, nb, min_overlap=8)
    return edge >= 8 and edge >= 0.6 * shorter


def _winner_key(seg: TranscriptSegment) -> tuple[int, float]:
    return (len(normalize_for_match(seg.text)), seg.end - seg.start)


def _is_seam_duplicate(
    a: TranscriptSegment,
    b: TranscriptSegment,
    cut_point: float,
    seam_margin_sec: float,
) -> bool:
    if a.chunk is None or b.chunk is None or abs(a.chunk - b.chunk) != 1:
        return False

    near_a = (
        abs(a.start - cut_point) <= seam_margin_sec or abs(a.end - cut_point) <= seam_margin_sec
    )
    near_b = (
        abs(b.start - cut_point) <= seam_margin_sec or abs(b.end - cut_point) <= seam_margin_sec
    )
    if not (near_a and near_b):
        return False

    dur_a = a.end - a.start
    dur_b = b.end - b.start
    overlap = min(a.end, b.end) - max(a.start, b.start)
    gap = max(a.start, b.start) - min(a.end, b.end)

    na = normalize_for_match(a.text)
    nb = normalize_for_match(b.text)
    if not na or not nb:
        return False

    if overlap > 0:
        if min(len(na), len(nb)) <= 2 and overlap < 0.5 * min(dur_a, dur_b):
            return False
        return texts_are_duplicate(a.text, b.text)

    if gap <= 1.5 and min(len(na), len(nb)) >= 4:
        span_ratio = min(dur_a, dur_b) / max(dur_a, dur_b)
        if span_ratio >= 0.5:
            return texts_are_duplicate(a.text, b.text)

    return False


def merge_chunk_segments(
    plan: ChunkPlan,
    chunk_segments: dict[int, list[TranscriptSegment]],
    *,
    seam_margin_sec: float = 20.0,
) -> list[TranscriptSegment]:
    """Offset chunk timestamps, cut at midpoints, and deduplicate overlapping seam fragments."""
    if not plan.chunks:
        return []

    last_idx = plan.chunks[-1].index
    kept: list[TranscriptSegment] = []

    for chunk in plan.chunks:
        raw_list = chunk_segments.get(chunk.index, [])
        for seg in raw_list:
            text = seg.text.strip()
            if not text:
                continue
            g_start = round(max(0.0, chunk.start + float(seg.start)), 3)
            g_end = round(min(plan.source_duration, chunk.start + float(seg.end)), 3)
            if g_end <= g_start:
                continue
            mid = 0.5 * (g_start + g_end)
            if chunk.index != 0 and mid < chunk.cut_start:
                continue
            if chunk.index != last_idx and mid >= chunk.cut_end:
                continue
            kept.append(
                TranscriptSegment(
                    start=g_start,
                    end=g_end,
                    speaker=seg.speaker,
                    text=text,
                    chunk=chunk.index,
                    cluster_id=f"{chunk.index}:{seg.speaker}",
                )
            )

    kept.sort(key=lambda s: (s.start, s.end))
    if len(plan.chunks) <= 1 or not kept:
        return kept

    dropped: set[int] = set()
    chunk_by_idx = {c.index: c for c in plan.chunks}

    for i in range(len(kept)):
        if i in dropped:
            continue
        seg_a = kept[i]
        for j in range(i + 1, len(kept)):
            if j in dropped:
                continue
            seg_b = kept[j]
            if seg_b.start - seg_a.end > seam_margin_sec + 2.0:
                break
            if seg_a.chunk is None or seg_b.chunk is None or abs(seg_a.chunk - seg_b.chunk) != 1:
                continue
            left_chunk = chunk_by_idx[min(seg_a.chunk, seg_b.chunk)]
            if _is_seam_duplicate(seg_a, seg_b, left_chunk.cut_end, seam_margin_sec):
                if _winner_key(seg_a) >= _winner_key(seg_b):
                    dropped.add(j)
                else:
                    dropped.add(i)
                    break

    merged = [seg for idx, seg in enumerate(kept) if idx not in dropped]
    merged.sort(key=lambda s: (s.start, s.end))
    return merged
