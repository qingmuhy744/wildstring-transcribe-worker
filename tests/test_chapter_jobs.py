import sys
from types import SimpleNamespace

import pytest

from wildstring_transcribe import status_web
from wildstring_transcribe.schemas import ClaimedJob


def test_chapter_claim_is_scoped_to_server_audio():
    payload = {
        "job_id": "job",
        "book_id": "b",
        "chapter_index": 0,
        "job_type": "transcribe",
        "audio_fetch_mode": "nas_only",
        "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job/audio",
        "extract_voiceprints": False,
    }
    job = ClaimedJob.from_dict(payload)
    assert job.episode_id == "book:b:0" and not job.extract_voiceprints
    for change in (
        {"chapter_index": -1},
        {"extract_voiceprints": True},
        {"source_audio_url": "https://example.invalid/book"},
        {"episode_id": "other"},
        {"track_id": "other"},
    ):
        with pytest.raises(ValueError, match="audiobook chapter"):
            ClaimedJob.from_dict(payload | change)


def test_missing_driver_cannot_replace_hardware_with_cuda_visible_memory(monkeypatch):
    cuda = SimpleNamespace(
        is_initialized=lambda: True,
        is_available=lambda: True,
        memory_allocated=lambda _: 1048576,
        memory_reserved=lambda _: 2097152,
        max_memory_allocated=lambda _: 3145728,
        get_device_properties=lambda _: SimpleNamespace(name="CUDA", total_memory=7708 * 1048576),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(status_web, "_query_nvidia_smi", lambda *a, **kw: None)
    assert status_web.sample_gpu_telemetry("cuda:0") == {
        "allocated_mib": 1,
        "reserved_mib": 2,
        "peak_mib": 3,
    }
