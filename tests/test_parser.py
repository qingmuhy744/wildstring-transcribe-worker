"""Tests for streaming state-machine MOSS transcript parser."""

from __future__ import annotations

from wildstring_transcribe.parser import TranscriptStreamParser, parse_transcript


def test_parse_standard_segments() -> None:
    raw = (
        "[0.31][S01]用声音碰撞世界[2.25]"
        "[3.06][S02]生动活泼[4.15]\n"
        "[5.36][S12]大家好，我是徐涛。[20.85]"
    )
    segs = parse_transcript(raw)
    assert len(segs) == 3
    assert segs[0].speaker == "S01"
    assert segs[0].text == "用声音碰撞世界"
    assert segs[2].speaker == "S12"
    assert segs[2].start == 5.36
    assert segs[2].end == 20.85


def test_preserves_literal_brackets() -> None:
    raw = "[1.0][S01]哈哈[笑]这个[1]和[999]都保留[5.5][6.0][S02]下一句[8.0]"
    segs = parse_transcript(raw)
    assert len(segs) == 2
    assert segs[0].text == "哈哈[笑]这个[1]和[999]都保留"
    assert segs[1].text == "下一句"


def test_skips_invalid_and_empty_segments() -> None:
    assert parse_transcript("[10.0][S01]倒置时间[9.0]") == []
    raw = (
        "[5.0][S01]无效时间[5.0]"
        "[12.0][S02]   [13.0]"
        "[14.0][BAD]坏标签[15.0]"
        "[16.0][S03]正常语句[18.5]"
    )
    segs = parse_transcript(raw)
    assert len(segs) == 1
    assert segs[0].speaker == "S03"
    assert segs[0].text == "正常语句"


def test_tolerates_truncated_tail() -> None:
    raw = "[0.5][S01]完整一句[2.0][2.5][S02]生成到一半被截断"
    segs = parse_transcript(raw)
    assert len(segs) == 1
    assert segs[0].text == "完整一句"


def test_streaming_matches_full_parse() -> None:
    raw = "[0.0][S01]第一句[2.0] [2.1][S02]第二[笑]句[4.5][4.6][S01]第三句[6.0]"
    expected = parse_transcript(raw)

    parser = TranscriptStreamParser()
    streamed = []
    for i in range(0, len(raw), 3):
        streamed.extend(parser.feed(raw[i : i + 3]))
    streamed.extend(parser.close())

    assert streamed == expected
