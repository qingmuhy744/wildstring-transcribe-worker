"""Tests for seam merging, overlap deduplication, and player schema validation."""

from __future__ import annotations

import json
import math
from pathlib import Path

from wildstring_transcribe.merge import merge_chunk_segments, texts_are_duplicate
from wildstring_transcribe.schemas import (
    ChunkPlan,
    ChunkSpec,
    TranscriptSegment,
    validate_player_segments,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_merge_ep407_seam() -> None:
    raw_plan = json.loads((FIXTURES_DIR / "ep407_chunks.json").read_text(encoding="utf-8"))
    plan = ChunkPlan.from_dict(raw_plan)
    plan.chunks = plan.chunks[:2]
    plan.cut_points = plan.cut_points[:1]
    plan.source_duration = plan.chunks[1].cut_end

    seam = json.loads((FIXTURES_DIR / "ep407_seam.json").read_text(encoding="utf-8"))
    chunk_0 = [TranscriptSegment(**row) for row in seam["chunk_0_tail"]]
    chunk_1 = [TranscriptSegment(**row) for row in seam["chunk_1_head"]]

    merged = merge_chunk_segments(plan, {0: chunk_0, 1: chunk_1})
    texts = [s.text for s in merged]

    assert len(merged) == 4
    assert merged[0].cluster_id == "0:S03"
    assert merged[1].cluster_id == "0:S05"
    assert "其实后来想起来" in texts[1]
    assert merged[2].cluster_id == "1:S02"
    assert "跟我自己得奖了一样" in texts[2]
    assert abs(merged[2].start - 623.376) < 0.002
    assert abs(merged[2].end - 631.976) < 0.002
    assert merged[3].text == "与我容焉。"
    assert not any(t.startswith("来讲，") for t in texts)
    assert not any(t.endswith("都感觉感觉。") for t in texts)


def test_merge_deduplicates_straddling_overlap_and_preserves_backchannels() -> None:
    plan = ChunkPlan(
        source="demo.wav",
        source_duration=200.0,
        target_sec=100.0,
        overlap_sec=15.0,
        merge_overlap_sec=30.0,
        cut_points=[100.0],
        silence_count=1,
        chunks=[
            ChunkSpec(0, 0.0, 115.0, 0.0, 100.0, True, 2000),
            ChunkSpec(1, 85.0, 115.0, 100.0, 200.0, True, 2000),
        ],
    )
    chunk_0 = [
        TranscriptSegment(94.0, 99.0, "S01", "今天我们讨论神经网络和光遗传学"),
        TranscriptSegment(99.2, 99.6, "S02", "嗯。"),
    ]
    chunk_1 = [
        TranscriptSegment(10.0, 21.0, "S01", "今天我们讨论神经网络和光遗传学的前沿突破"),
        TranscriptSegment(15.2, 15.6, "S02", "嗯。"),
    ]
    assert texts_are_duplicate(chunk_0[0].text, chunk_1[0].text)

    merged = merge_chunk_segments(plan, {0: chunk_0, 1: chunk_1})
    long_segs = [s for s in merged if "光遗传学" in s.text]
    assert len(long_segs) == 1
    assert long_segs[0].text == "今天我们讨论神经网络和光遗传学的前沿突破"

    backchannels = [s for s in merged if s.text == "嗯。"]
    assert len(backchannels) == 2


def test_validate_player_segments() -> None:
    raw = [
        TranscriptSegment(start=5.0, end=8.0, speaker="徐涛", text=" 第二句 "),
        TranscriptSegment(start=1.0, end=3.0, speaker=" ", text="第一句"),
        TranscriptSegment(start=4.0, end=4.0, speaker="S01", text="零时长"),
        TranscriptSegment(start=4.0, end=5.0, speaker="S01", text="   "),
        TranscriptSegment(start=math.nan, end=6.0, speaker="S01", text="NaN"),
    ]
    rows = validate_player_segments(raw)
    assert rows == [
        {"start": 1.0, "end": 3.0, "speaker": "说话人", "text": "第一句"},
        {"start": 5.0, "end": 8.0, "speaker": "徐涛", "text": "第二句"},
    ]
