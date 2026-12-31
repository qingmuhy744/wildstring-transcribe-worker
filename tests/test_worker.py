"""Tests for stateless HTTP pull worker, token isolation, and fallback."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import urllib.parse
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

from wildstring_transcribe.runtime import WorkerRuntime
from wildstring_transcribe.schemas import (
    ClaimedJob,
    CompletePayload,
    JobCancelledError,
    PipelineMetrics,
)
from wildstring_transcribe.transcribe import ChunkTranscriptionOutput, parse_transcript
from wildstring_transcribe.worker import (
    WildStringWorkerClient,
    WorkerAuthError,
    WorkerConfig,
    WorkerJobError,
    WorkerProtocolUpgradeError,
    run_worker_loop,
)


def _wav_bytes(seconds: float = 1.5) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(16000 * seconds), dtype=np.float32), 16000, format="WAV")
    return buf.getvalue()


class _StubTranscriber:
    backend_name = "stub"
    model_name = "stub-moss"

    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.unloaded = 0

    def transcribe_chunk(self, _audio_path: Path, *, prompt: str, max_new_tokens: int):
        if self.fail:
            raise RuntimeError("boom during inference")
        text = "[0.1][S01]我是徐涛。[1.2]"
        return ChunkTranscriptionOutput(
            text=text,
            segments=parse_transcript(text),
            prompt_tokens=10,
            generated_tokens=20,
            wall_sec=0.05,
        )

    def unload(self) -> None:
        self.unloaded += 1


def test_claim_empty_queue_and_auth_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") == "Bearer bad":
            return httpx.Response(401)
        if request.url.path.endswith("/claim"):
            return httpx.Response(204)
        return httpx.Response(404)

    client_ok = WildStringWorkerClient(
        "https://nas.example.com",
        "good",
        "pc-1",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client_ok.claim_job({}) is None

    client_bad = WildStringWorkerClient(
        "https://nas.example.com",
        "bad",
        "pc-1",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(WorkerAuthError):
        client_bad.claim_job({})


def test_worker_cdn_success_never_sends_auth() -> None:
    events: list[tuple[str, str, str | None]] = []
    completed_bodies: list[dict] = []
    audio_bytes = _wav_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization")
        events.append((request.method, str(request.url), auth))

        if request.url.host == "cdn.example.com":
            assert auth is None
            return httpx.Response(
                200,
                content=audio_bytes,
                headers={"Content-Type": "audio/wav"},
            )
        assert auth == "Bearer secret-tok"
        assert request.headers.get("x-wildstring-worker-protocol") == "1"

        if request.url.path == "/api/v1/podcasts/transcription-jobs/claim":
            return httpx.Response(
                200,
                json={
                    "job_id": "job-1",
                    "episode_id": "ep-1",
                    "source_audio_url": "https://cdn.example.com/ep.wav",
                    "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-1/audio",
                    "hotwords": ["徐涛"],
                    "lease_sec": 600,
                },
            )
        if request.url.path == "/api/v1/podcasts/transcription-jobs/job-1/progress":
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/api/v1/podcasts/transcription-jobs/job-1/complete":
            completed_bodies.append(json.loads(request.read().decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="secret-tok",
        worker_name="pc",
        once=True,
    )
    worker_client = WildStringWorkerClient(
        cfg.server_url,
        cfg.token,
        cfg.worker_name,
        client=http_client,
    )
    transcriber = _StubTranscriber()
    runtime = WorkerRuntime("cpu", "float32", 180.0, "cpu")

    rc = run_worker_loop(cfg, worker_client, transcriber, runtime)
    assert rc == 0
    assert transcriber.unloaded >= 1
    assert len(completed_bodies) == 1
    body = completed_bodies[0]
    assert body["protocol_version"] == 1
    assert body["worker_name"] == "pc"
    assert body["metrics"]["audio_source"] == "rss_direct"
    assert body["metrics"]["downloaded_bytes"] == len(audio_bytes)
    assert "download" in body["metrics"]["stage_seconds"]
    assert "preprocess" in body["metrics"]["stage_seconds"]
    assert "inference" in body["metrics"]["stage_seconds"]
    assert len(body["segments"]) == 1
    assert body["segments"][0]["cluster_id"] == "0:S01"
    assert any(url == "https://cdn.example.com/ep.wav" and auth is None for _, url, auth in events)


def test_worker_cdn_404_falls_back_to_nas_and_protects_redirect(tmp_path: Path) -> None:
    audio_bytes = _wav_bytes()
    seen_headers: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append((str(request.url), request.headers.get("authorization")))
        if request.url.host == "cdn.example.com":
            return httpx.Response(404)
        if request.url.host == "nas.example.com" and request.url.path.endswith("/audio"):
            assert request.headers.get("authorization") == "Bearer secret-tok"
            return httpx.Response(
                302,
                headers={"Location": "https://offsite-storage.example.net/ep.wav"},
            )
        if request.url.host == "offsite-storage.example.net":
            assert "authorization" not in request.headers
            return httpx.Response(
                200,
                content=audio_bytes,
                headers={"Content-Type": "audio/wav"},
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    worker_client = WildStringWorkerClient(
        "https://nas.example.com",
        "secret-tok",
        "pc",
        client=http_client,
    )
    job = ClaimedJob(
        job_id="job-2",
        episode_id="ep-2",
        source_audio_url="https://cdn.example.com/missing.wav",
        nas_audio_url="/api/v1/podcasts/transcription-jobs/job-2/audio",
    )
    out_path = worker_client.download_audio(job, tmp_path)
    assert out_path.is_file()
    assert out_path.read_bytes() == audio_bytes
    assert any(
        u.startswith("https://offsite-storage.example.net/") and auth is None
        for u, auth in seen_headers
    )


def test_worker_failure_reports_fail_and_idle_unloads() -> None:
    fail_calls: list[dict] = []
    audio_bytes = _wav_bytes()
    claim_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal claim_count
        if request.url.host == "cdn.example.com":
            return httpx.Response(200, content=audio_bytes, headers={"Content-Type": "audio/wav"})
        if request.url.path.endswith("/claim"):
            claim_count += 1
            if claim_count == 1:
                return httpx.Response(
                    200,
                    json={
                        "job_id": "job-fail",
                        "episode_id": "ep-fail",
                        "source_audio_url": "https://cdn.example.com/ep.wav",
                        "nas_audio_url": None,
                    },
                )
            return httpx.Response(204)
        if request.url.path.endswith("/progress"):
            return httpx.Response(200, json={"ok": True})
        if request.url.path.endswith("/fail"):
            fail_calls.append(json.loads(request.read().decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    stop_event = threading.Event()
    sleep_calls = 0

    def fake_sleep(_sec: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls >= 2:
            stop_event.set()

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="secret-tok",
        worker_name="pc",
        once=False,
        poll_interval_sec=0.01,
        idle_unload_sec=0.0,
    )
    worker_client = WildStringWorkerClient(
        cfg.server_url,
        cfg.token,
        cfg.worker_name,
        client=http_client,
    )
    transcriber = _StubTranscriber(fail=True)
    runtime = WorkerRuntime("cpu", "float32", 180.0, "cpu")

    rc = run_worker_loop(
        cfg,
        worker_client,
        transcriber,
        runtime,
        stop_event=stop_event,
        sleep_fn=fake_sleep,
    )
    assert rc == 0
    assert len(fail_calls) == 1
    assert "boom during inference" in fail_calls[0]["error"]
    assert transcriber.unloaded >= 2


def test_worker_nas_only_compact_and_download_guardrails(tmp_path: Path) -> None:
    audio_bytes = _wav_bytes()
    cdn_hit = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal cdn_hit
        if request.url.host == "cdn.example.com":
            cdn_hit = True
            return httpx.Response(200, content=audio_bytes)
        if request.url.path.endswith("/audio"):
            assert request.headers.get("authorization") == "Bearer tok"
            return httpx.Response(
                200,
                content=audio_bytes,
                headers={
                    "Content-Type": "audio/ogg",
                    "X-Wildstring-Audio-Mode": "compact",
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    worker_client = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc",
        max_audio_bytes=len(audio_bytes),
        client=http_client,
    )
    job = ClaimedJob.from_dict(
        {
            "job_id": "job-compact",
            "episode_id": "ep-1",
            "audio_fetch_mode": "nas_only",
            "source_audio_url": "https://cdn.example.com/should-not-touch.mp3",
            "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-compact/audio?compact=1",
        }
    )
    dl = worker_client.download_audio_with_metadata(job, tmp_path)
    assert not cdn_hit
    assert dl.audio_source == "nas_compact"
    assert dl.downloaded_bytes == len(audio_bytes)
    assert dl.path.suffix == ".ogg"

    bad_scheme_job = ClaimedJob(
        job_id="job-bad",
        episode_id="ep-2",
        source_audio_url="file:///etc/passwd",
        nas_audio_url=None,
    )
    with pytest.raises(RuntimeError, match="Unable to download audio"):
        worker_client.download_audio_with_metadata(bad_scheme_job, tmp_path)

    tiny_limit_client = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc",
        max_audio_bytes=16,
        client=http_client,
    )
    with pytest.raises(RuntimeError, match="Unable to download audio"):
        tiny_limit_client.download_audio_with_metadata(job, tmp_path)


def test_worker_aborts_cleanly_on_409_cancellation() -> None:
    audio_bytes = _wav_bytes()
    fail_called = False
    complete_called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fail_called, complete_called
        if request.url.host == "cdn.example.com":
            return httpx.Response(200, content=audio_bytes, headers={"Content-Type": "audio/wav"})
        if request.url.path.endswith("/claim"):
            return httpx.Response(
                200,
                json={
                    "job_id": "job-cancel",
                    "episode_id": "ep-cancel",
                    "source_audio_url": "https://cdn.example.com/ep.wav",
                    "nas_audio_url": None,
                },
            )
        if request.url.path.endswith("/progress"):
            return httpx.Response(409, json={"detail": "job_cancelled"})
        if request.url.path.endswith("/fail"):
            fail_called = True
            return httpx.Response(200, json={"ok": True})
        if request.url.path.endswith("/complete"):
            complete_called = True
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc",
        once=True,
    )
    worker_client = WildStringWorkerClient(
        cfg.server_url,
        cfg.token,
        cfg.worker_name,
        client=http_client,
    )
    transcriber = _StubTranscriber()
    runtime = WorkerRuntime("cpu", "float32", 180.0, "cpu")

    rc = run_worker_loop(cfg, worker_client, transcriber, runtime)
    assert rc == 0
    assert not fail_called
    assert not complete_called
    assert transcriber.unloaded >= 1


def test_worker_audio_sha256_mismatch_falls_back_to_nas_compact(tmp_path: Path) -> None:
    rss_bytes = _wav_bytes(1.0)
    nas_compact_bytes = _wav_bytes(1.5)
    expected_sha = hashlib.sha256(b"canonical-original-audio").hexdigest()
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.host == "cdn.example.com":
            return httpx.Response(200, content=rss_bytes, headers={"Content-Type": "audio/wav"})
        if request.url.path.endswith("/audio"):
            return httpx.Response(
                200,
                content=nas_compact_bytes,
                headers={
                    "Content-Type": "audio/ogg",
                    "X-Wildstring-Audio-Mode": "compact",
                },
            )
        return httpx.Response(404)

    worker_client = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    job = ClaimedJob.from_dict(
        {
            "job_id": "job-dai",
            "episode_id": "ep-dai",
            "source_audio_url": "https://cdn.example.com/dai.wav",
            "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-dai/audio?compact=1",
            "audio_sha256": expected_sha,
        }
    )
    dl = worker_client.download_audio_with_metadata(job, tmp_path)
    assert dl.audio_source == "nas_compact"
    assert dl.downloaded_bytes == len(nas_compact_bytes)
    assert any(urllib.parse.urlsplit(u).hostname == "cdn.example.com" for u in seen_urls)
    assert any("/audio?compact=1" in u for u in seen_urls)

    # Without NAS fallback, SHA mismatch raises structured audio_checksum_mismatch
    job_no_nas = ClaimedJob.from_dict(
        {
            "job_id": "job-dai-2",
            "episode_id": "ep-dai-2",
            "source_audio_url": "https://cdn.example.com/dai.wav",
            "audio_sha256": expected_sha,
        }
    )
    with pytest.raises(WorkerJobError) as exc_info:
        worker_client.download_audio_with_metadata(job_no_nas, tmp_path)
    assert exc_info.value.error_code == "audio_checksum_mismatch"


def test_worker_duration_drift_falls_back_to_nas(tmp_path: Path) -> None:
    rss_bytes = _wav_bytes(1.0)
    nas_bytes = _wav_bytes(1.5)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cdn.example.com":
            return httpx.Response(200, content=rss_bytes, headers={"Content-Type": "audio/wav"})
        if request.url.path.endswith("/audio"):
            return httpx.Response(
                200,
                content=nas_bytes,
                headers={"Content-Type": "audio/wav", "X-Wildstring-Audio-Mode": "original"},
            )
        return httpx.Response(404)

    worker_client = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc",
        duration_probe=lambda _p: 150.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    job = ClaimedJob.from_dict(
        {
            "job_id": "job-drift",
            "episode_id": "ep-drift",
            "source_audio_url": "https://cdn.example.com/ad-inserted.wav",
            "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-drift/audio",
            "audio_duration_sec": 100.0,
        }
    )
    dl = worker_client.download_audio_with_metadata(job, tmp_path)
    assert dl.audio_source == "nas_original"


def test_worker_voiceprint_only_job_and_capabilities() -> None:
    audio_bytes = _wav_bytes(2.0)
    claim_bodies: list[dict] = []
    completed_bodies: list[dict] = []

    class _FakeVp:
        embedder_id = "campplus-onnx"
        embedding_model_id = "campplus-zh-cn-192"

        def __init__(self) -> None:
            self.unloaded = 0

        def embed_waveform(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray | None:
            if len(audio) < int(0.5 * sample_rate):
                return None
            vec = np.zeros(192, dtype=np.float32)
            vec[0] = 1.0
            return vec

        def unload(self) -> None:
            self.unloaded += 1

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/claim"):
            claim_bodies.append(json.loads(request.read().decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "job_id": "job-vp-1",
                    "episode_id": "ep-vp-1",
                    "job_type": "voiceprint_only",
                    "audio_fetch_mode": "nas_only",
                    "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-vp-1/audio",
                    "input_segments": [
                        {
                            "start": 0.1,
                            "end": 1.8,
                            "speaker": "S01",
                            "text": "嗨大家好，我是徐涛。",
                            "chunk": 0,
                            "cluster_id": "0:S01",
                            "confidence": 0.95,
                        }
                    ],
                },
            )
        if request.url.path.endswith("/audio"):
            return httpx.Response(
                200,
                content=audio_bytes,
                headers={"Content-Type": "audio/wav", "X-Wildstring-Audio-Mode": "original"},
            )
        if request.url.path.endswith("/progress"):
            return httpx.Response(200, json={"ok": True})
        if request.url.path.endswith("/complete"):
            assert request.headers.get("idempotency-key") == "job-vp-1:complete:nas-vp"
            completed_bodies.append(json.loads(request.read().decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    vp = _FakeVp()
    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="nas-vp",
        once=True,
        job_types=("voiceprint_only",),
    )
    worker_client = WildStringWorkerClient(
        cfg.server_url,
        cfg.token,
        cfg.worker_name,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    runtime = WorkerRuntime("cpu", "float32", 180.0, "cpu")
    rc = run_worker_loop(cfg, worker_client, None, runtime, voiceprint_extractor=vp)
    assert rc == 0
    assert vp.unloaded >= 1
    assert claim_bodies[0]["capabilities"]["job_types"] == ["voiceprint_only"]
    assert claim_bodies[0]["capabilities"]["engines"] == []
    assert claim_bodies[0]["capabilities"]["voiceprint_backends"] == ["campplus-onnx"]
    assert len(completed_bodies) == 1
    body = completed_bodies[0]
    assert body["job_type"] == "voiceprint_only"
    assert body["transcription_model"] is None
    assert body["embedding_model"] == "campplus-zh-cn-192"
    assert "0:S01" in body["cluster_embeddings"]
    assert [s["name"] for s in body["cue_seeds"]] == ["徐涛"]
    assert body["segments"][0]["confidence"] == 0.95
    assert body["metrics"]["audio_sha256"] == hashlib.sha256(audio_bytes).hexdigest()


def test_complete_retries_on_429_and_503_with_idempotency_key() -> None:
    attempts = 0
    idem_keys: list[str | None] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        idem_keys.append(request.headers.get("idempotency-key"))
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        if attempts == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"accepted": True})

    client = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc-retry",
        retry_max_attempts=3,
        retry_sleep_fn=lambda s: sleeps.append(s),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    payload = CompletePayload(
        protocol_version=1,
        transcription_model="stub",
        embedding_model=None,
        segments=[],
        cluster_embeddings={},
        cue_seeds=[],
        metrics=PipelineMetrics(
            audio_duration_sec=1.0,
            total_chunks=1,
            elapsed_sec=0.1,
            realtime_factor=10.0,
            backend="stub",
            device="cpu",
            dtype="float32",
            transcription_model="stub",
            embedding_model=None,
            peak_vram_mib=None,
        ),
        worker_name="pc-retry",
    )
    res = client.complete_job("job-r1", payload)
    assert res == {"accepted": True}
    assert attempts == 3
    assert idem_keys == ["job-r1:complete:pc-retry"] * 3
    assert sleeps == [1.0, 2.0]

    # 409 on complete raises JobCancelledError
    client_409 = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc-retry",
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(409))),
    )
    with pytest.raises(JobCancelledError):
        client_409.complete_job("job-r1", payload)


def test_worker_daemon_survives_transient_claim_errors() -> None:
    attempts = 0
    sleeps: list[float] = []
    stop_event = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        if request.url.path.endswith("/claim"):
            attempts += 1
            if attempts == 1:
                raise httpx.ConnectError("NAS restarting")
            if attempts == 2:
                return httpx.Response(502, text="Bad Gateway")
            stop_event.set()
            return httpx.Response(204)
        return httpx.Response(404)

    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc",
        once=False,
        poll_interval_sec=2.0,
    )
    client = WildStringWorkerClient(
        cfg.server_url,
        cfg.token,
        cfg.worker_name,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    rc = run_worker_loop(
        cfg,
        client,
        _StubTranscriber(),
        WorkerRuntime("cpu", "float32", 180.0, "cpu"),
        stop_event=stop_event,
        sleep_fn=lambda s: sleeps.append(s),
    )
    assert rc == 0
    assert attempts == 3
    assert sleeps == [2.0, 4.0]


def test_worker_rejects_truncated_audio_and_blocks_ssrf_redirects(tmp_path: Path) -> None:
    short_wav = _wav_bytes(1.5)
    fail_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cdn.example.com" and request.url.path == "/redirect-ssrf":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest"})
        if request.url.path.endswith("/claim"):
            return httpx.Response(
                200,
                json={
                    "job_id": "job-trunc",
                    "episode_id": "ep-trunc",
                    "audio_fetch_mode": "nas_only",
                    "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-trunc/audio?compact=1",
                    "audio_duration_sec": 120.0,
                },
            )
        if request.url.path.endswith("/audio"):
            return httpx.Response(
                200,
                content=short_wav,
                headers={"Content-Type": "audio/ogg", "X-Wildstring-Audio-Mode": "compact"},
            )
        if request.url.path.endswith("/progress"):
            return httpx.Response(200, json={"ok": True})
        if request.url.path.endswith("/fail"):
            fail_bodies.append(json.loads(request.read().decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = WildStringWorkerClient("https://nas.example.com", "tok", "pc", client=http_client)

    # SSRF redirect to link-local metadata IP must be blocked
    ssrf_job = ClaimedJob(
        job_id="job-ssrf",
        episode_id="ep-ssrf",
        source_audio_url="https://cdn.example.com/redirect-ssrf",
        nas_audio_url=None,
    )
    with pytest.raises(WorkerJobError) as exc_info:
        client.download_audio_with_metadata(ssrf_job, tmp_path)
    assert exc_info.value.error_code == "audio_download_failed"

    # Direct loopback IP must be blocked
    loopback_job = ClaimedJob(
        job_id="job-lb",
        episode_id="ep-lb",
        source_audio_url="http://127.0.0.1:8080/internal.mp3",
        nas_audio_url=None,
    )
    with pytest.raises(WorkerJobError):
        client.download_audio_with_metadata(loopback_job, tmp_path)

    # Truncated audio (1.5s vs expected 120s) fails with audio_decode_failed
    cfg = WorkerConfig(
        server_url="https://nas.example.com", token="tok", worker_name="pc", once=True
    )
    rc = run_worker_loop(
        cfg,
        client,
        _StubTranscriber(),
        WorkerRuntime("cpu", "float32", 180.0, "cpu"),
    )
    assert rc == 0
    assert len(fail_bodies) == 1
    assert fail_bodies[0]["error_code"] == "audio_decode_failed"
    assert fail_bodies[0]["retryable"] is True


def test_protocol_v1_426_upgrade_required_stops_immediately() -> None:
    claim_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal claim_calls
        assert request.headers.get("x-wildstring-worker-protocol") == "1"
        if request.url.path.endswith("/claim"):
            claim_calls += 1
            body = json.loads(request.read().decode("utf-8"))
            assert body["protocol_version"] == 1
            assert "supports_prefetch" not in body["capabilities"]
            return httpx.Response(426, text="Worker protocol v1 required")
        return httpx.Response(426, text="Upgrade Required")

    client = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc-v1",
        retry_max_attempts=3,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc-v1",
        once=False,
        poll_interval_sec=0.1,
    )
    with pytest.raises(WorkerProtocolUpgradeError):
        run_worker_loop(
            cfg, client, _StubTranscriber(), WorkerRuntime("cpu", "float32", 180.0, "cpu")
        )
    assert claim_calls == 1

    # Also ensure 426 on progress and complete raises immediately with no retries
    with pytest.raises(WorkerProtocolUpgradeError):
        client.report_progress(
            "job-1", stage="transcribing", chunk=1, total_chunks=2, elapsed_sec=1.0
        )
    payload = CompletePayload(
        protocol_version=1,
        transcription_model="stub",
        embedding_model=None,
        segments=[],
        cluster_embeddings={},
        cue_seeds=[],
        metrics=PipelineMetrics(
            audio_duration_sec=1.0,
            total_chunks=1,
            elapsed_sec=0.1,
            realtime_factor=10.0,
            backend="stub",
            device="cpu",
            dtype="float32",
            transcription_model="stub",
            embedding_model=None,
            peak_vram_mib=None,
        ),
        worker_name="pc-v1",
    )
    with pytest.raises(WorkerProtocolUpgradeError):
        client.complete_job("job-1", payload)


def test_after_chunk_capability_and_priority_lyrics_preemption() -> None:
    from wildstring_transcribe.lyrics_align import AlignedLyricLine, AlignedWord, NoneVocalSeparator

    podcast_wav = _wav_bytes(28.0)
    song_wav = _wav_bytes(4.0)

    # First verify after_chunk is NOT advertised when only transcribe is enabled
    seen_only_transcribe_caps: list[dict] = []

    def handler_no_lyrics(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/claim"):
            seen_only_transcribe_caps.append(
                json.loads(request.read().decode("utf-8"))["capabilities"]
            )
            return httpx.Response(204)
        return httpx.Response(404)

    c_no = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc-pod",
        client=httpx.Client(transport=httpx.MockTransport(handler_no_lyrics)),
    )
    run_worker_loop(
        WorkerConfig(
            server_url="https://nas.example.com",
            token="tok",
            worker_name="pc-pod",
            once=True,
            job_types=("transcribe",),
        ),
        c_no,
        _StubTranscriber(),
        WorkerRuntime("cpu", "float32", 8.0, "cpu"),
    )
    assert "after_chunk" not in seen_only_transcribe_caps[0]

    # Now test full preemption flow:
    # Chunk 1 progress returns priority_pending=True -> priority claim returns 200 lyrics_align
    # Chunk 2 progress returns priority_pending=True -> priority claim returns 204 (immediate resume)
    claim_requests: list[dict] = []
    progress_stages: list[tuple[str, str]] = []
    completed: dict[str, dict] = {}
    podcast_claimed = False
    priority_claims = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal podcast_claimed, priority_claims
        path = request.url.path
        if path.endswith("/claim"):
            body = json.loads(request.read().decode("utf-8"))
            claim_requests.append(body)
            caps = body["capabilities"]
            if caps.get("priority_only") is True:
                priority_claims += 1
                assert caps["job_types"] == ["lyrics_align"]
                if priority_claims == 1:
                    return httpx.Response(
                        200,
                        json={
                            "job_id": "job-song-1",
                            "track_id": "trk-99",
                            "job_type": "lyrics_align",
                            "audio_fetch_mode": "nas_only",
                            "nas_audio_url": "/api/v1/tracks/trk-99/audio",
                            "lyrics_text": "第一句唱词\n第二句唱词",
                            "lyrics_line_ids": ["id-a", "id-b"],
                            "lyrics_mode": "align",
                            "lyrics_lead_ms": 0,
                        },
                    )
                return httpx.Response(204)
            if not podcast_claimed:
                podcast_claimed = True
                assert caps.get("after_chunk") is True
                return httpx.Response(
                    200,
                    json={
                        "job_id": "job-pod-1",
                        "episode_id": "ep-pod-1",
                        "job_type": "transcribe",
                        "audio_fetch_mode": "nas_only",
                        "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-pod-1/audio",
                        "chunk_target_sec": 8.0,
                        "lease_sec": 600,
                    },
                )
            return httpx.Response(204)
        if path.endswith("/job-pod-1/audio"):
            return httpx.Response(200, content=podcast_wav, headers={"Content-Type": "audio/wav"})
        if path == "/api/v1/tracks/trk-99/audio":
            return httpx.Response(200, content=song_wav, headers={"Content-Type": "audio/wav"})
        if path.endswith("/progress"):
            jid = path.split("/")[-2]
            pbody = json.loads(request.read().decode("utf-8"))
            progress_stages.append((jid, pbody["stage"]))
            if jid == "job-pod-1" and pbody["stage"] == "transcribing" and pbody["chunk"] in {1, 2}:
                return httpx.Response(200, json={"ok": True, "priority_pending": True})
            return httpx.Response(200, json={"ok": True, "priority_pending": False})
        if path.endswith("/complete"):
            jid = path.split("/")[-2]
            completed[jid] = json.loads(request.read().decode("utf-8"))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    class _TrackingAligner:
        aligner_id = "stub-align"

        def __init__(self) -> None:
            self.unloaded = 0

        def align(self, _wav: Path, lines, **_kw):
            return (
                [
                    AlignedLyricLine(
                        text=ln.display_text,
                        time_ms=500 + i * 1500,
                        end_ms=1800 + i * 1500,
                        words=[
                            AlignedWord(
                                text=ln.display_text[0],
                                start_ms=500 + i * 1500,
                                end_ms=900 + i * 1500,
                                confidence=0.95,
                            )
                        ],
                        confidence=0.95,
                        line_id=ln.line_id,
                    )
                    for i, ln in enumerate(lines)
                ],
                "stub-ctc",
            )

        def unload(self) -> None:
            self.unloaded += 1

    transcriber = _StubTranscriber()
    aligner = _TrackingAligner()
    client = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc-dual",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc-dual",
        once=True,
        job_types=("transcribe", "lyrics_align"),
        chunk_target_sec=8.0,
        overlap_sec=1.0,
    )
    rc = run_worker_loop(
        cfg,
        client,
        transcriber,
        WorkerRuntime("cpu", "float32", 8.0, "cpu"),
        lyrics_separator=NoneVocalSeparator(),
        lyrics_aligner=aligner,
    )
    assert rc == 0
    assert priority_claims == 2
    assert set(completed.keys()) == {"job-pod-1", "job-song-1"}
    # MOSS was unloaded for priority song, and aligner was unloaded before podcast resumed
    assert transcriber.unloaded >= 1
    assert aligner.unloaded >= 1
    # Priority song emitted separating + aligning stages and strict line_ids
    song_stages = [st for jid, st in progress_stages if jid == "job-song-1"]
    assert "separating" in song_stages
    assert "aligning" in song_stages
    song_res = completed["job-song-1"]["lyrics_result"]
    assert [d["line_id"] for d in song_res["line_diagnostics"]] == ["id-a", "id-b"]
    assert "separating" in completed["job-song-1"]["metrics"]["stage_seconds"]
    assert "aligning" in completed["job-song-1"]["metrics"]["stage_seconds"]


@pytest.mark.parametrize(
    "asr_types", [("transcribe",), ("audiobook",), ("transcribe", "audiobook")]
)
def test_bounded_1slot_prefetch_preserves_hotwords_and_priority(asr_types: tuple[str, ...]) -> None:
    from wildstring_transcribe.lyrics_align import AlignedLyricLine, NoneVocalSeparator

    pod_wav = _wav_bytes(3.0)
    song_wav = _wav_bytes(3.0)
    stop_event = threading.Event()
    prefetch_audio_served = threading.Event()
    order_completed: list[str] = []
    before_prefetch_claims: list[dict] = []
    prompts: list[str] = []
    progress_calls: list[tuple[str, str]] = []
    prefetch_claimed = False
    pod1_claimed = False
    song_served = False

    def target(index: int) -> dict:
        if asr_types[0 if index == 0 else -1] == "audiobook":
            return {"book_id": "test-book", "chapter_index": index, "extract_voiceprints": False}
        return {"episode_id": f"ep-{index + 1}"}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal prefetch_claimed, pod1_claimed, song_served
        path = request.url.path
        if path.endswith("/claim"):
            caps = json.loads(request.read().decode("utf-8"))["capabilities"]
            if caps.get("prefetch_only") is True:
                assert caps["job_types"] == list(asr_types)
                if not prefetch_claimed:
                    prefetch_claimed = True
                    return httpx.Response(
                        200,
                        json={
                            "job_id": "job-pod-prefetched",
                            **target(1),
                            "hotwords": [" 吴承瀚 ", "光遗传学", "吴承瀚"],
                            "job_type": "transcribe",
                            "audio_fetch_mode": "nas_only",
                            "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-pod-prefetched/audio",
                            "lease_sec": 600,
                        },
                    )
                return httpx.Response(204)
            if caps.get("before_prefetch") is True:
                before_prefetch_claims.append(caps)
                assert caps["job_types"] == ["lyrics_align"]
                assert "priority_only" not in caps
                assert "after_chunk" not in caps
                if not song_served:
                    song_served = True
                    return httpx.Response(
                        200,
                        json={
                            "job_id": "job-prio-song",
                            "track_id": "trk-prio",
                            "job_type": "lyrics_align",
                            "audio_fetch_mode": "nas_only",
                            "nas_audio_url": "/api/v1/tracks/trk-prio/audio",
                            "lyrics_text": "优先单曲唱词",
                            "lyrics_line_ids": ["prio-1"],
                            "lyrics_lead_ms": 0,
                        },
                    )
                return httpx.Response(204)
            assert "priority_only" not in caps
            if not pod1_claimed:
                pod1_claimed = True
                return httpx.Response(
                    200,
                    json={
                        "job_id": "job-pod-1",
                        **target(0),
                        "hotwords": ["徐涛"],
                        "job_type": "transcribe",
                        "audio_fetch_mode": "nas_only",
                        "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-pod-1/audio",
                        "lease_sec": 600,
                    },
                )
            stop_event.set()
            return httpx.Response(204)
        if path.endswith("/audio"):
            content = song_wav if "trk-prio" in path else pod_wav
            if "job-pod-prefetched" in path:
                prefetch_audio_served.set()
            return httpx.Response(200, content=content, headers={"Content-Type": "audio/wav"})
        if path.endswith("/progress"):
            jid = path.split("/")[-2]
            stage = json.loads(request.read().decode("utf-8"))["stage"]
            progress_calls.append((jid, stage))
            return httpx.Response(200, json={"ok": True})
        if path.endswith("/complete"):
            jid = path.split("/")[-2]
            order_completed.append(jid)
            if len(order_completed) >= 3:
                stop_event.set()
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    class _SlowFirstChunkTranscriber(_StubTranscriber):
        def transcribe_chunk(self, audio_path: Path, *, prompt: str, max_new_tokens: int):
            # Wait deterministically for the background prefetch thread to download + normalize
            import time

            prompts.append(prompt)
            if prefetch_audio_served.wait(timeout=3.0):
                time.sleep(0.35)
            return super().transcribe_chunk(
                audio_path, prompt=prompt, max_new_tokens=max_new_tokens
            )

    class _MiniAligner:
        aligner_id = "stub"

        def align(self, _wav: Path, lines, **_kw):
            return (
                [
                    AlignedLyricLine(
                        text=ln.display_text,
                        time_ms=500,
                        end_ms=2000,
                        confidence=0.9,
                        line_id=ln.line_id,
                    )
                    for ln in lines
                ],
                "stub-ctc",
            )

        def unload(self) -> None:
            return None

    client = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc-pref",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc-pref",
        once=False,
        poll_interval_sec=0.05,
        job_types=(*asr_types, "lyrics_align"),
        enable_after_chunk=False,
        enable_prefetch=True,
    )
    rc = run_worker_loop(
        cfg,
        client,
        _SlowFirstChunkTranscriber(),
        WorkerRuntime("cpu", "float32", 180.0, "cpu"),
        lyrics_separator=NoneVocalSeparator(),
        lyrics_aligner=_MiniAligner(),
        stop_event=stop_event,
        sleep_fn=lambda _s: None,
    )
    assert rc == 0
    assert prefetch_claimed is True
    assert [prompt.split("热词提示：")[-1] for prompt in prompts] == ["徐涛", "吴承瀚、光遗传学"]
    assert len(before_prefetch_claims) >= 2
    # Pre-inference progress check confirmed the prefetched lease before transcribing
    assert ("job-pod-prefetched", "chunking") in progress_calls
    # Song ran via before_prefetch (even without after_chunk!) BEFORE prefetched podcast
    assert order_completed == ["job-pod-1", "job-prio-song", "job-pod-prefetched"]


def test_prefetched_job_cancelled_before_inference_is_discarded() -> None:
    pod_wav = _wav_bytes(3.0)
    stop_event = threading.Event()
    prefetch_audio_served = threading.Event()
    completed: list[str] = []
    failed: list[str] = []
    transcribed_calls = 0
    pod1_claimed = False
    prefetch_claimed = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pod1_claimed, prefetch_claimed
        path = request.url.path
        if path.endswith("/claim"):
            caps = json.loads(request.read().decode("utf-8"))["capabilities"]
            if caps.get("prefetch_only") is True:
                if not prefetch_claimed:
                    prefetch_claimed = True
                    return httpx.Response(
                        200,
                        json={
                            "job_id": "job-pod-cancelled",
                            "episode_id": "ep-cancelled",
                            "job_type": "transcribe",
                            "audio_fetch_mode": "nas_only",
                            "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-pod-cancelled/audio",
                            "lease_sec": 600,
                        },
                    )
                return httpx.Response(204)
            if not pod1_claimed:
                pod1_claimed = True
                return httpx.Response(
                    200,
                    json={
                        "job_id": "job-pod-1",
                        "episode_id": "ep-1",
                        "job_type": "transcribe",
                        "audio_fetch_mode": "nas_only",
                        "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-pod-1/audio",
                        "lease_sec": 600,
                    },
                )
            stop_event.set()
            return httpx.Response(204)
        if path.endswith("/audio"):
            if "job-pod-cancelled" in path:
                prefetch_audio_served.set()
            return httpx.Response(200, content=pod_wav, headers={"Content-Type": "audio/wav"})
        if path.endswith("/progress"):
            jid = path.split("/")[-2]
            if jid == "job-pod-cancelled":
                return httpx.Response(409, text="job_cancelled")
            return httpx.Response(200, json={"ok": True})
        if path.endswith("/complete"):
            completed.append(path.split("/")[-2])
            return httpx.Response(200, json={"ok": True})
        if path.endswith("/fail"):
            failed.append(path.split("/")[-2])
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    class _CountingTranscriber(_StubTranscriber):
        def transcribe_chunk(self, audio_path: Path, *, prompt: str, max_new_tokens: int):
            nonlocal transcribed_calls
            transcribed_calls += 1
            import time

            if prefetch_audio_served.wait(timeout=3.0):
                time.sleep(0.35)
            return super().transcribe_chunk(
                audio_path, prompt=prompt, max_new_tokens=max_new_tokens
            )

    client = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc-pref-cancel",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc-pref-cancel",
        once=False,
        poll_interval_sec=0.05,
        job_types=("transcribe",),
        enable_prefetch=True,
    )
    rc = run_worker_loop(
        cfg,
        client,
        _CountingTranscriber(),
        WorkerRuntime("cpu", "float32", 180.0, "cpu"),
        stop_event=stop_event,
        sleep_fn=lambda _s: None,
    )
    assert rc == 0
    assert prefetch_claimed is True
    # Only job-pod-1 ran inference; cancelled prefetched job was discarded before inference!
    assert transcribed_calls == 1
    assert completed == ["job-pod-1"]
    assert failed == []


def test_lyrics_align_invalid_line_ids_fails_non_retryable() -> None:
    from wildstring_transcribe.lyrics_align import NoneVocalSeparator

    song_wav = _wav_bytes(3.0)
    fail_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/claim"):
            return httpx.Response(
                200,
                json={
                    "job_id": "job-bad-ids",
                    "track_id": "trk-1",
                    "job_type": "lyrics_align",
                    "audio_fetch_mode": "nas_only",
                    "nas_audio_url": "/api/v1/tracks/trk-1/audio",
                    "lyrics_text": "第一句\n第二句",
                    "lyrics_line_ids": ["only-one-id"],
                },
            )
        if request.url.path.endswith("/audio"):
            return httpx.Response(200, content=song_wav, headers={"Content-Type": "audio/wav"})
        if request.url.path.endswith("/progress"):
            return httpx.Response(200, json={"ok": True})
        if request.url.path.endswith("/fail"):
            fail_bodies.append(json.loads(request.read().decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    class _DummyAligner:
        aligner_id = "stub"

        def align(self, _wav: Path, _lines, **_kw):
            raise AssertionError("align should not run on invalid line_ids")

        def unload(self) -> None:
            return None

    client = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc-bad",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc-bad",
        once=True,
        job_types=("lyrics_align",),
    )
    rc = run_worker_loop(
        cfg,
        client,
        None,
        WorkerRuntime("cpu", "float32", 180.0, "cpu"),
        lyrics_separator=NoneVocalSeparator(),
        lyrics_aligner=_DummyAligner(),
    )
    assert rc == 0
    assert len(fail_bodies) == 1
    assert fail_bodies[0]["error_code"] == "invalid_lyrics_line_ids"
    assert fail_bodies[0]["retryable"] is False


def test_claim_job_long_poll_wait_sec_and_loop_wakeup() -> None:
    seen_waits: list[int | None] = []
    seen_timeouts: list[float | None] = []
    stop_event = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/claim"):
            payload = json.loads(request.read().decode("utf-8"))
            seen_waits.append(payload.get("wait_sec"))
            ext_timeout = request.extensions.get("timeout", {})
            seen_timeouts.append(ext_timeout.get("read"))
            stop_event.set()
            return httpx.Response(204)
        return httpx.Response(404)

    client = WildStringWorkerClient(
        "https://nas.example.com",
        "tok",
        "pc-longpoll",
        timeout=5.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.claim_job({"job_types": ["text_embed"]}, wait_sec=40) is None
    assert seen_waits == [25]
    assert seen_timeouts[0] is not None and seen_timeouts[0] >= 35.0

    seen_waits.clear()
    stop_event.clear()
    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc-longpoll",
        poll_interval_sec=30.0,
        once=False,
        job_types=("voiceprint_only",),
    )

    class _StubVp:
        embedder_id = "campplus-onnx"
        embedding_model_id = "campplus"

        def extract(self, *_a, **_kw):
            return {}

        def unload(self) -> None:
            return None

    rc = run_worker_loop(
        cfg,
        client,
        None,
        WorkerRuntime("cpu", "float32", 180.0, "cpu"),
        voiceprint_extractor=_StubVp(),
        stop_event=stop_event,
    )
    assert rc == 0
    assert seen_waits == [25]
