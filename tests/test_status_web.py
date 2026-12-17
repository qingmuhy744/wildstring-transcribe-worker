"""Tests for the zero-dependency read-only worker status web dashboard."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request

import pytest

from wildstring_transcribe import cli
from wildstring_transcribe.status_web import (
    StatusWebServer,
    WorkerStatusTracker,
    _parse_nvidia_smi_csv,
)


def test_status_tracker_lifecycle_and_secret_redaction() -> None:
    tracker = WorkerStatusTracker(
        worker_name="company-pc",
        server_url="https://user:pass@music.example.com:8443/some/path?token=abc",
        job_types=("transcribe", "voiceprint_only"),
        engine_id="moss-hf",
        device="cpu",
        dtype="fp32",
        voiceprint_model="campplus-zh-cn-192",
        poll_interval_sec=15.0,
        idle_unload_sec=120.0,
    )
    test_logger = logging.getLogger("wildstring_transcribe.test_status_web")
    prev_level = test_logger.level
    test_logger.setLevel(logging.INFO)
    handler = tracker.attach_logger("wildstring_transcribe.test_status_web")
    try:
        test_logger.info("Leaked token test wstw_SuperSecretToken123456 should be scrubbed")
        tracker.mark_idle()
        tracker.mark_job_claimed(
            job_id="job-123",
            episode_id="ep-456",
            job_type="transcribe",
            fetch_mode="source_first",
            audio_duration_sec=600.0,
        )
        tracker.mark_job_downloaded(audio_source="source_cdn", downloaded_bytes=10 * 1024 * 1024)
        tracker.mark_job_progress(stage="transcribing", chunk=2, total_chunks=4)
        snap_running = tracker.snapshot()
        assert snap_running["server_url"] == "https://music.example.com:8443"
        assert snap_running["state"] == "running"
        assert snap_running["models_loaded"] is True
        assert snap_running["current_job"]["stage"] == "transcribing"
        assert snap_running["current_job"]["chunk"] == 2
        assert snap_running["current_job"]["total_chunks"] == 4
        assert snap_running["current_job"]["audio_source"] == "source_cdn"
        assert any("wstw_***" in row["message"] for row in snap_running["logs"])
        assert all("SuperSecretToken123456" not in row["message"] for row in snap_running["logs"])

        tracker.mark_job_finished(
            status="completed",
            segments=120,
            clusters=3,
            cue_seeds=2,
            elapsed_sec=45.2,
            rtf=13.27,
            audio_source="source_cdn",
        )
        snap_idle = tracker.snapshot()
        assert snap_idle["state"] == "idle"
        assert snap_idle["current_job"] is None
        assert len(snap_idle["history"]) == 1
        assert snap_idle["history"][0]["segments"] == 120
        assert snap_idle["unload_in_sec"] is not None

        tracker.mark_models_unloaded()
        assert tracker.snapshot()["models_loaded"] is False

        tracker.mark_claim_error("failed auth wstw_AnotherSecret999", consecutive=2)
        snap_err = tracker.snapshot()
        assert snap_err["state"] == "reconnecting"
        assert snap_err["consecutive_errors"] == 2
        assert "AnotherSecret999" not in (snap_err["last_error"] or "")
        assert "wstw_***" in (snap_err["last_error"] or "")
    finally:
        tracker.detach_logger(handler, "wildstring_transcribe.test_status_web")
        test_logger.setLevel(prev_level)


def test_status_web_server_endpoints() -> None:
    tracker = WorkerStatusTracker(
        worker_name="company-pc",
        server_url="https://music.example.com",
        job_types=("transcribe",),
        engine_id="moss-hf",
        device="cpu",
        dtype="fp32",
        voiceprint_model="campplus-zh-cn-192",
        poll_interval_sec=15.0,
        idle_unload_sec=120.0,
    )
    tracker.mark_idle()
    server = StatusWebServer(tracker, host="127.0.0.1", port=0)
    server.start()
    try:
        assert server.port > 0
        base = server.url

        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:  # nosec B310
            assert resp.status == 200
            assert "text/html" in resp.headers.get("Content-Type", "")
            assert resp.headers.get("Cache-Control") == "no-store"
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            html = resp.read().decode("utf-8")
            assert "WildString Transcribe Worker" in html

        with urllib.request.urlopen(f"{base}/healthz", timeout=5) as resp:  # nosec B310
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health == {"ok": True, "state": "idle", "worker_name": "company-pc"}

        head_req = urllib.request.Request(f"{base}/healthz", method="HEAD")
        with urllib.request.urlopen(head_req, timeout=5) as resp:  # nosec B310
            assert resp.status == 200
            assert resp.read() == b""

        with urllib.request.urlopen(f"{base}/api/status", timeout=5) as resp:  # nosec B310
            assert resp.status == 200
            status = json.loads(resp.read().decode("utf-8"))
            assert status["worker_name"] == "company-pc"
            assert status["state"] == "idle"
            assert status["poll_count"] == 1

        with pytest.raises(urllib.error.HTTPError) as exc_not_found:
            urllib.request.urlopen(f"{base}/nope", timeout=5)  # nosec B310
        assert exc_not_found.value.code == 404

        post_req = urllib.request.Request(f"{base}/api/status", data=b"{}", method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc_post:
            urllib.request.urlopen(post_req, timeout=5)  # nosec B310
        assert exc_post.value.code == 501
    finally:
        server.stop()


def test_cli_status_host_and_port_env_and_flags(monkeypatch) -> None:
    monkeypatch.setenv("WILDSTRING_STATUS_HOST", "100.64.0.241")
    monkeypatch.setenv("WILDSTRING_STATUS_PORT", "8765")
    parser = cli.build_parser()
    args = parser.parse_args(["worker"])
    assert args.status_host == "100.64.0.241"
    assert args.status_port == 8765

    args_override = parser.parse_args(
        ["worker", "--status-host", "0.0.0.0", "--status-port", "9001"]
    )
    assert args_override.status_host == "0.0.0.0"
    assert args_override.status_port == 9001


def test_parse_nvidia_smi_csv() -> None:
    parsed = _parse_nvidia_smi_csv("NVIDIA GeForce RTX 5060 Laptop GPU, 97, 3461, 8151, 65\n")
    assert parsed == {
        "name": "NVIDIA GeForce RTX 5060 Laptop GPU",
        "utilization_pct": 97,
        "used_mib": 3461,
        "total_mib": 8151,
        "temperature_c": 65,
    }
    partial = _parse_nvidia_smi_csv("Tesla T4, [N/A], 1024, 15360, N/A\n")
    assert partial == {
        "name": "Tesla T4",
        "utilization_pct": None,
        "used_mib": 1024,
        "total_mib": 15360,
        "temperature_c": None,
    }
    assert _parse_nvidia_smi_csv("") is None
