"""Subtitle and plain-text transcript exporters for local CLI output."""

from __future__ import annotations

import json

from wildstring_transcribe.schemas import TranscriptSegment, validate_player_segments


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    ms = round(max(0.0, float(seconds)) * 1000)
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_txt_timestamp(seconds: float) -> str:
    """Format seconds as [H:MM:SS] for readable plain-text transcripts."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"[{hours}:{minutes:02d}:{secs:02d}]"


def export_segments_json(segments: list[TranscriptSegment]) -> str:
    """Serialize WildString Web/Android player-compatible segments.json."""
    rows = validate_player_segments(segments)
    return json.dumps(rows, ensure_ascii=False, indent=2) + "\n"


def export_srt(segments: list[TranscriptSegment], *, show_speaker: bool = True) -> str:
    """Export segments as UTF-8 SRT subtitles."""
    rows = validate_player_segments(segments)
    blocks: list[str] = []
    for idx, row in enumerate(rows, start=1):
        prefix = f"{row['speaker']}: " if show_speaker and row["speaker"] else ""
        blocks.append(
            "\n".join(
                [
                    str(idx),
                    f"{format_srt_timestamp(row['start'])} --> {format_srt_timestamp(row['end'])}",
                    f"{prefix}{row['text']}",
                ]
            )
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def export_txt(segments: list[TranscriptSegment]) -> str:
    """Export segments as timestamped readable plain text."""
    rows = validate_player_segments(segments)
    lines = [
        f"{format_txt_timestamp(row['start'])} {row['speaker']}: {row['text']}" for row in rows
    ]
    return "\n".join(lines) + ("\n" if lines else "")
