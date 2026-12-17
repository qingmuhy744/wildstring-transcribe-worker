"""Tests for Protocol v2 whitelisted telemetry and local hardware tuning policies."""

from __future__ import annotations

import io
import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import soundfile as sf

from wildstring_transcribe import __version__, status_web
from wildstring_transcribe.runtime import WorkerRuntime
from wildstring_transcribe.transcribe import ChunkTranscriptionOutput, parse_transcript
from wildstring_transcribe.tuning import (
    HardwareFingerprint,
    TuningProfileStore,
    build_worker_telemetry,
    record_job_outcome,
    resolve_tuning,
)
from wildstring_transcribe.worker import (
    WildStringWorkerClient,
    WorkerConfig,
    run_worker_loop,
)

_ALLOWED_TELEMETRY_KEYS = {"gpu", "models_loaded", "active_job_id", "version", "tuning"}
_ALLOWED_GPU_KEYS = {
    "name",
    "utilization_pct",
    "used_mib",
    "total_mib",
    "temperature_c",
    "allocated_mib",
    "reserved_mib",
    "peak_mib",
}
_ALLOWED_TUNING_KEYS = {
    "mode",
    "source",
    "prefetch",
    "idle_unload_sec",
    "chunk_target_sec",
    "vram_limit_mib",
    "wait_limit_sec",
}


def _wav_bytes(seconds: float = 2.0) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(16000 * seconds), dtype=np.float32), 16000, format="WAV")
    return buf.getvalue()


def test_sample_gpu_telemetry_non_blocking_caching_and_no_torch_init(monkeypatch) -> None:
    import time

    status_web._GPU_CACHE.clear()
    status_web._GPU_REFRESH_IN_FLIGHT.clear()

    # CPU / MPS return None without invoking nvidia-smi
    called = 0

    def _fail_if_called(*_a, **_kw):
        nonlocal called
        called += 1
        raise AssertionError("nvidia-smi must not run on non-CUDA device")

    monkeypatch.setattr(status_web.subprocess, "run", _fail_if_called)
    assert status_web.sample_gpu_telemetry("cpu") is None
    assert status_web.sample_gpu_telemetry("mps") is None
    assert called == 0

    # Simulate a slow cold nvidia-smi wakeup (blocked until released)
    started = threading.Event()
    release = threading.Event()
    smi_calls = 0

    def _slow_mock_run(*_a, **_kw):
        nonlocal smi_calls
        smi_calls += 1
        started.set()
        release.wait(timeout=3.0)
        return SimpleNamespace(
            returncode=0,
            stdout="NVIDIA GeForce RTX 5060 Laptop GPU, N/A, 3417, 8151, [N/A]\n",
        )

    # Also inject a fake uninitialized torch module: must NOT trigger CUDA init!
    class _FakeCuda:
        @staticmethod
        def is_initialized() -> bool:
            return False

        @staticmethod
        def is_available() -> bool:
            raise AssertionError("must not call is_available when CUDA context is not initialized")

        @staticmethod
        def get_device_properties(_idx: int):
            raise AssertionError("must not initialize CUDA context for telemetry")

    monkeypatch.setitem(status_web.sys.modules, "torch", SimpleNamespace(cuda=_FakeCuda()))
    monkeypatch.setattr(status_web.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(status_web.subprocess, "run", _slow_mock_run)

    # Cold non-blocking call MUST return None immediately (<100ms) while refreshing in background
    t0 = time.monotonic()
    snap_cold = status_web.sample_gpu_telemetry("cuda:0")
    cold_elapsed = time.monotonic() - t0
    assert snap_cold is None
    assert cold_elapsed < 0.2
    assert started.wait(timeout=2.0)

    # Second concurrent call coalesces into the single in-flight background refresh
    assert status_web.sample_gpu_telemetry("cuda:0") is None
    assert smi_calls == 1

    # Once background refresh finishes, subsequent calls hit cache immediately (<5ms)
    release.set()
    deadline = time.monotonic() + 2.0
    snap_warm = None
    while time.monotonic() < deadline:
        snap_warm = status_web.sample_gpu_telemetry("cuda:0")
        if snap_warm is not None:
            break
        time.sleep(0.01)

    assert smi_calls == 1
    assert snap_warm == {
        "name": "NVIDIA GeForce RTX 5060 Laptop GPU",
        "used_mib": 3417,
        "total_mib": 8151,
    }
    assert set(snap_warm.keys()) <= _ALLOWED_GPU_KEYS
    assert "utilization_pct" not in snap_warm
    assert "temperature_c" not in snap_warm

    # Expired cache (> _GPU_CACHE_MAX_AGE_SEC) is NOT reported as live
    status_web._GPU_CACHE[0] = (
        time.monotonic() - status_web._GPU_CACHE_MAX_AGE_SEC - 5.0,
        {"name": "Stale GPU", "used_mib": 999, "total_mib": 8151},
    )
    release.clear()
    started.clear()
    assert status_web.sample_gpu_telemetry("cuda:0") is None
    release.set()
    # Wait briefly for background thread cleanup
    time.sleep(0.05)

    # Explicit blocking timeout failure degrades cleanly to None
    status_web._GPU_CACHE.clear()

    def _mock_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=4.0)

    monkeypatch.setattr(status_web.subprocess, "run", _mock_timeout)
    assert status_web.sample_gpu_telemetry("cuda:0", allow_blocking=True) is None


def test_build_worker_telemetry_strict_whitelist_no_leaks() -> None:
    rt = WorkerRuntime("cuda:0", "bfloat16", 540.0, "cuda")
    tuning = resolve_tuning(
        mode="bounded",
        runtime=rt,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        vram_limit_mib=6144,
        wait_limit_sec=45.0,
        field_sources={"vram_limit_mib": "env", "wait_limit_sec": "cli"},
        gpu_snapshot={"name": "RTX 5060", "used_mib": 1000, "total_mib": 8151},
    )
    telem = build_worker_telemetry(
        device="cuda:0",
        models_loaded=True,
        active_job_id="job-123",
        tuning=tuning,
        gpu_override={
            "name": "RTX 5060",
            "utilization_pct": 72,
            "used_mib": 3400,
            "total_mib": 8151,
            "temperature_c": None,
            "secret_token": "wstw_should_never_appear",
            "logs": "sensitive",
        },
    )
    assert set(telem.keys()) == _ALLOWED_TELEMETRY_KEYS
    assert telem["version"] == __version__
    assert telem["models_loaded"] is True
    assert telem["active_job_id"] == "job-123"
    assert set(telem["gpu"].keys()) == {"name", "utilization_pct", "used_mib", "total_mib"}
    assert set(telem["tuning"].keys()) <= _ALLOWED_TUNING_KEYS
    assert telem["tuning"]["mode"] == "bounded"
    assert telem["tuning"]["source"] == "cli"
    assert telem["tuning"]["vram_limit_mib"] == 6144
    assert telem["tuning"]["wait_limit_sec"] == 45.0
    # Bounded wait_limit_sec=45s * 8x baseline RTF = 360s (capped downward, never upward!)
    assert telem["tuning"]["chunk_target_sec"] == 360.0
    serialized = json.dumps(telem)
    assert "wstw_" not in serialized
    assert "sensitive" not in serialized


def test_tuning_modes_precedence_profile_invalidation_and_oom_degradation(tmp_path: Path) -> None:
    store = TuningProfileStore(tmp_path / "tuning_profiles.json")
    rt_cuda = WorkerRuntime("cuda:0", "bfloat16", 540.0, "cuda")

    fp_a = HardwareFingerprint(
        device="cuda:0",
        gpu_name="RTX 5060",
        gpu_total_mib=8151,
        engine_id="moss-hf",
        model_name="MOSS-Transcribe-Diarize",
        dtype="bfloat16",
    ).digest()
    fp_b = HardwareFingerprint(
        device="cuda:0",
        gpu_name="RTX 5090",
        gpu_total_mib=32768,
        engine_id="moss-hf",
        model_name="MOSS-Transcribe-Diarize",
        dtype="bfloat16",
    ).digest()
    assert fp_a != fp_b

    # 1) Auto without samples: conservative defaults, never enlarges chunk_target_sec
    t_auto = resolve_tuning(
        mode="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        gpu_snapshot={"name": "RTX 5060", "used_mib": 1200, "total_mib": 8151},
    )
    assert t_auto.mode == "auto"
    assert t_auto.source == "default"
    assert t_auto.chunk_target_sec == 540.0
    assert t_auto.prefetch is False
    assert t_auto.idle_unload_sec == 120.0

    # 2) Record successful run -> saved under fp_a, NOT visible under fp_b
    t_after, degraded = record_job_outcome(
        store,
        fp_a,
        t_auto,
        job_type="transcribe",
        success=True,
        audio_duration_sec=600.0,
        wall_sec=60.0,
        download_sec=3.0,
        peak_vram_mib=4800,
    )
    assert degraded is False
    assert store.get_profile(fp_a) is not None
    assert store.get_profile(fp_b) is None

    # Reuse measured profile on fp_a -> source == "measured"
    t_measured = resolve_tuning(
        mode="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        profile=store.get_profile(fp_a),
    )
    assert t_measured.source == "measured"
    assert t_measured.chunk_target_sec == 540.0  # never enlarged

    # Even if profile had a larger chunk_target_sec, auto never exceeds device baseline
    bad_prof = store.get_profile(fp_a)
    assert bad_prof is not None
    bad_prof["last_good"]["chunk_target_sec"] = 999.0
    t_clamped = resolve_tuning(
        mode="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        profile=bad_prof,
    )
    assert t_clamped.chunk_target_sec == 540.0

    # 3) Manual file/env/cli override always wins over measured profile
    t_manual = resolve_tuning(
        mode="auto",
        runtime=rt_cuda,
        requested_prefetch=True,
        requested_idle_unload_sec=240.0,
        requested_chunk_target_sec=300.0,
        field_sources={"prefetch": "file", "idle_unload_sec": "env", "chunk_target_sec": "cli"},
        profile=store.get_profile(fp_a),
    )
    assert t_manual.source == "cli"
    assert t_manual.prefetch is True
    assert t_manual.idle_unload_sec == 240.0
    assert t_manual.chunk_target_sec == 300.0

    # 4) Bounded mode with tight VRAM disables unlocked prefetch and tightens idle_unload_sec
    t_bounded = resolve_tuning(
        mode="bounded",
        runtime=rt_cuda,
        requested_prefetch=True,
        requested_idle_unload_sec=180.0,
        requested_chunk_target_sec=None,
        vram_limit_mib=5120,
        wait_limit_sec=30.0,
        field_sources={"vram_limit_mib": "file", "wait_limit_sec": "file"},
        gpu_snapshot={"name": "RTX 5060", "used_mib": 2000, "total_mib": 8151},
        profile=store.get_profile(fp_a),  # measured RTF = 10x -> 30s * 10 = 300s
    )
    assert t_bounded.prefetch is False
    assert t_bounded.idle_unload_sec == 60.0
    assert t_bounded.chunk_target_sec == 300.0
    assert t_bounded.source == "file"

    # 5) Fixed mode preserves exact user settings and emits warnings when limits aren't satisfied
    t_fixed = resolve_tuning(
        mode="fixed",
        runtime=WorkerRuntime("cpu", "float32", 180.0, "cpu"),
        requested_prefetch=True,
        requested_idle_unload_sec=200.0,
        requested_chunk_target_sec=180.0,
        vram_limit_mib=4096,
        wait_limit_sec=30.0,
        field_sources={"tuning_mode": "cli"},
    )
    assert t_fixed.mode == "fixed"
    assert t_fixed.prefetch is True
    assert t_fixed.chunk_target_sec == 180.0
    assert len(t_fixed.warnings) == 2

    # 6) OOM degradation between jobs shrinks unlocked chunk, disables unlocked prefetch, respects locked fields
    t_oom, degraded_oom = record_job_outcome(
        store,
        fp_a,
        t_auto,
        job_type="transcribe",
        success=False,
        oom=True,
    )
    assert degraded_oom is True
    assert t_oom.prefetch is False
    assert t_oom.idle_unload_sec <= 60.0
    assert t_oom.chunk_target_sec < t_auto.chunk_target_sec

    # Locked fields stay untouched on OOM degradation
    t_locked_oom, _ = record_job_outcome(
        store,
        fp_a,
        t_manual,
        job_type="transcribe",
        success=False,
        oom=True,
    )
    assert t_locked_oom.prefetch is True
    assert t_locked_oom.idle_unload_sec == 240.0
    assert t_locked_oom.chunk_target_sec == 300.0


def test_worker_claim_and_progress_send_top_level_telemetry_without_status_web(
    tmp_path: Path,
) -> None:
    from wildstring_transcribe.lyrics_align import AlignedLyricLine, NoneVocalSeparator

    pod_wav = _wav_bytes(28.0)
    song_wav = _wav_bytes(3.0)
    claim_payloads: list[dict] = []
    progress_payloads: list[tuple[str, dict]] = []
    pod_claimed = False
    prio_served = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pod_claimed, prio_served
        path = request.url.path
        if path.endswith("/claim"):
            body = json.loads(request.read().decode("utf-8"))
            claim_payloads.append(body)
            caps = body["capabilities"]
            assert "telemetry" not in caps
            if caps.get("priority_only") is True:
                if not prio_served:
                    prio_served = True
                    return httpx.Response(
                        200,
                        json={
                            "job_id": "job-song-t",
                            "track_id": "trk-t",
                            "job_type": "lyrics_align",
                            "audio_fetch_mode": "nas_only",
                            "nas_audio_url": "/api/v1/tracks/trk-t/audio",
                            "lyrics_text": "一句歌词",
                            "lyrics_line_ids": ["l-1"],
                            "lyrics_lead_ms": 0,
                        },
                    )
                return httpx.Response(204)
            if not pod_claimed:
                pod_claimed = True
                return httpx.Response(
                    200,
                    json={
                        "job_id": "job-pod-t",
                        "episode_id": "ep-t",
                        "job_type": "transcribe",
                        "audio_fetch_mode": "nas_only",
                        "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-pod-t/audio",
                        "chunk_target_sec": 8.0,
                    },
                )
            return httpx.Response(204)
        if path.endswith("/audio"):
            content = song_wav if "trk-t" in path else pod_wav
            return httpx.Response(200, content=content, headers={"Content-Type": "audio/wav"})
        if path.endswith("/progress"):
            jid = path.split("/")[-2]
            pbody = json.loads(request.read().decode("utf-8"))
            progress_payloads.append((jid, pbody))
            if jid == "job-pod-t" and pbody["stage"] == "transcribing" and pbody["chunk"] == 1:
                return httpx.Response(200, json={"ok": True, "priority_pending": True})
            return httpx.Response(200, json={"ok": True})
        if path.endswith("/complete"):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    class _StubT:
        backend_name = "stub"
        model_name = "stub-moss"

        def transcribe_chunk(self, _audio_path: Path, *, prompt: str, max_new_tokens: int):
            _ = (prompt, max_new_tokens)
            text = "[0.2][S01]测试播客内容。[3.0]"
            return ChunkTranscriptionOutput(
                text=text,
                segments=parse_transcript(text),
                prompt_tokens=10,
                generated_tokens=20,
                wall_sec=0.02,
            )

        def unload(self) -> None:
            return None

    class _StubAlign:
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

    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="wstw_super_secret_token",
        worker_name="pc-telem",
        once=True,
        status_port=0,  # Explicitly disabled: no local HTTP server required!
        job_types=("transcribe", "lyrics_align"),
        chunk_target_sec=8.0,
        overlap_sec=1.0,
        tuning_mode="bounded",
        wait_limit_sec=60.0,
        tuning_field_sources={"chunk_target_sec": "cli", "wait_limit_sec": "env"},
        tuning_profile_path=tmp_path / "profiles.json",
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
        _StubT(),
        WorkerRuntime("cpu", "float32", 8.0, "cpu"),
        lyrics_separator=NoneVocalSeparator(),
        lyrics_aligner=_StubAlign(),
        stop_event=threading.Event(),
    )
    assert rc == 0
    assert len(claim_payloads) >= 2
    assert len(progress_payloads) >= 2

    # First claim (idle): top-level telemetry present, gpu omitted on CPU, active_job_id is None
    first_telem = claim_payloads[0]["telemetry"]
    assert set(first_telem.keys()) <= _ALLOWED_TELEMETRY_KEYS
    assert "gpu" not in first_telem
    assert first_telem["active_job_id"] is None
    assert first_telem["version"] == __version__
    assert first_telem["tuning"]["mode"] == "bounded"
    assert first_telem["tuning"]["source"] == "cli"
    assert "wstw_" not in json.dumps(first_telem)

    # Second claim (chunk-boundary priority_only): active_job_id is the podcast job
    assert claim_payloads[1]["telemetry"]["active_job_id"] == "job-pod-t"

    # Progress telemetry tracks active_job_id across both podcast and preempting song
    pod_progress_ids = {
        p["telemetry"]["active_job_id"] for jid, p in progress_payloads if jid == "job-pod-t"
    }
    song_progress_ids = {
        p["telemetry"]["active_job_id"] for jid, p in progress_payloads if jid == "job-song-t"
    }
    assert pod_progress_ids == {"job-pod-t"}
    assert song_progress_ids == {"job-song-t"}
    for _, pbody in progress_payloads:
        assert set(pbody["telemetry"].keys()) <= _ALLOWED_TELEMETRY_KEYS
        assert "gpu" not in pbody["telemetry"]
        assert "wstw_" not in json.dumps(pbody["telemetry"])

    # Profile store persisted measured outcomes per job_type without modifying any .env file
    saved = json.loads((tmp_path / "profiles.json").read_text(encoding="utf-8"))
    assert len(saved["profiles"]) == 1
    prof = next(iter(saved["profiles"].values()))
    assert prof["by_job_type"]["transcribe"]["samples"] == 1


def test_cuda_cold_start_defers_fingerprint_and_recomputes_at_next_job_boundary(
    monkeypatch,
    tmp_path: Path,
) -> None:
    store_path = tmp_path / "tuning_profiles.json"
    store = TuningProfileStore(store_path)

    # Pre-seed separate profiles for Card A (RTX 5060) and Card B (RTX 5090)
    fp_5060 = HardwareFingerprint(
        device="cuda:0",
        gpu_name="NVIDIA GeForce RTX 5060 Laptop GPU",
        gpu_total_mib=8151,
        engine_id="stub",
        model_name="stub-moss",
        dtype="bfloat16",
    ).digest()
    fp_5090 = HardwareFingerprint(
        device="cuda:0",
        gpu_name="NVIDIA GeForce RTX 5090",
        gpu_total_mib=32768,
        engine_id="stub",
        model_name="stub-moss",
        dtype="bfloat16",
    ).digest()
    store.save_profile(
        fp_5060,
        {
            "last_good": {
                "prefetch": True,
                "idle_unload_sec": 180.0,
                "chunk_target_sec": 300.0,
            },
            "by_job_type": {},
            "updated_at": 100.0,
        },
    )
    store.save_profile(
        fp_5090,
        {
            "last_good": {
                "prefetch": True,
                "idle_unload_sec": 300.0,
                "chunk_target_sec": 540.0,
            },
            "by_job_type": {},
            "updated_at": 100.0,
        },
    )

    # Simulate non-blocking cold start: GPU telemetry is None on poll 1, then arrives before poll 2
    gpu_state: dict[str, dict | None] = {"value": None}
    monkeypatch.setattr("wildstring_transcribe.worker.warm_gpu_telemetry", lambda _dev: None)
    monkeypatch.setattr(
        "wildstring_transcribe.worker.sample_gpu_telemetry",
        lambda _dev: dict(gpu_state["value"]) if gpu_state["value"] is not None else None,
    )
    monkeypatch.setattr(
        "wildstring_transcribe.tuning.sample_gpu_telemetry",
        lambda _dev: dict(gpu_state["value"]) if gpu_state["value"] is not None else None,
    )

    claim_bodies: list[dict] = []
    stop_event = threading.Event()
    pod_wav = _wav_bytes(2.0)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/claim"):
            body = json.loads(request.read().decode("utf-8"))
            claim_bodies.append(body)
            if len(claim_bodies) == 1:
                # GPU telemetry finishes warming up in background AFTER poll 1!
                # RTX 5060 with another app using 5000 MiB -> only 3151 MiB free (< 4096)
                gpu_state["value"] = {
                    "name": "NVIDIA GeForce RTX 5060 Laptop GPU",
                    "utilization_pct": 15,
                    "used_mib": 5000,
                    "total_mib": 8151,
                    "temperature_c": 48,
                }
                return httpx.Response(204)
            if len(claim_bodies) == 2:
                return httpx.Response(
                    200,
                    json={
                        "job_id": "job-cuda-1",
                        "episode_id": "ep-cuda-1",
                        "job_type": "transcribe",
                        "audio_fetch_mode": "nas_only",
                        "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-cuda-1/audio",
                    },
                )
            stop_event.set()
            return httpx.Response(204)
        if path.endswith("/audio"):
            return httpx.Response(200, content=pod_wav, headers={"Content-Type": "audio/wav"})
        if path.endswith("/progress"):
            return httpx.Response(200, json={"ok": True})
        if path.endswith("/complete"):
            stop_event.set()
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    class _StubCudaEngine:
        backend_name = "stub"
        model_name = "stub-moss"

        def transcribe_chunk(self, _audio_path: Path, *, prompt: str, max_new_tokens: int):
            _ = (prompt, max_new_tokens)
            text = "[0.2][S01]冷启动验证。[1.5]"
            return ChunkTranscriptionOutput(
                text=text,
                segments=parse_transcript(text),
                prompt_tokens=10,
                generated_tokens=20,
                wall_sec=0.02,
            )

        def unload(self) -> None:
            return None

    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc-cuda",
        once=False,
        poll_interval_sec=0.01,
        job_types=("transcribe",),
        tuning_mode="bounded",
        vram_limit_mib=7000,
        tuning_field_sources={"tuning_mode": "cli", "vram_limit_mib": "env"},
        tuning_profile_path=store_path,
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
        _StubCudaEngine(),
        WorkerRuntime("cuda:0", "bfloat16", 540.0, "cuda"),
        stop_event=stop_event,
        sleep_fn=lambda _s: None,
    )
    assert rc == 0
    assert len(claim_bodies) == 2

    # Poll 1 (cold start, GPU=None): conservative default, no gpu field, no unknown-card profile read
    c1 = claim_bodies[0]
    assert "gpu" not in c1["telemetry"]
    assert c1["capabilities"]["chunk_target_sec"] == 540.0
    assert c1["telemetry"]["tuning"]["chunk_target_sec"] == 540.0

    # Poll 2 (safe job boundary after GPU name+total_mib arrived):
    # - Matched RTX 5060 profile (chunk=300s, NOT 5090's 540s!)
    # - Applied bounded tight-VRAM rule (only 3151 MiB free -> prefetch=False, idle_unload_sec=60s!)
    c2 = claim_bodies[1]
    assert c2["telemetry"]["gpu"]["name"] == "NVIDIA GeForce RTX 5060 Laptop GPU"
    assert c2["telemetry"]["gpu"]["total_mib"] == 8151
    assert c2["capabilities"]["chunk_target_sec"] == 300.0
    assert c2["telemetry"]["tuning"]["chunk_target_sec"] == 300.0
    assert c2["telemetry"]["tuning"]["prefetch"] is False
    assert c2["telemetry"]["tuning"]["idle_unload_sec"] == 60.0

    # Store contains ONLY the 2 real card fingerprints (zero generic unknown-card profile!)
    saved = json.loads(store_path.read_text(encoding="utf-8"))
    assert set(saved["profiles"].keys()) == {fp_5060, fp_5090}
    assert saved["profiles"][fp_5060]["by_job_type"]["transcribe"]["samples"] == 1

    # Also verify broken sensor (CUDA with GPU always None) NEVER writes a generic unknown-card profile
    unknown_store_path = tmp_path / "unknown_only.json"
    gpu_state["value"] = None
    served_once = False

    def handler_no_sensor(request: httpx.Request) -> httpx.Response:
        nonlocal served_once
        path = request.url.path
        if path.endswith("/claim"):
            if not served_once:
                served_once = True
                return httpx.Response(
                    200,
                    json={
                        "job_id": "job-nosensor",
                        "episode_id": "ep-nosensor",
                        "job_type": "transcribe",
                        "audio_fetch_mode": "nas_only",
                        "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-nosensor/audio",
                    },
                )
            return httpx.Response(204)
        if path.endswith("/audio"):
            return httpx.Response(200, content=pod_wav, headers={"Content-Type": "audio/wav"})
        if path.endswith("/progress") or path.endswith("/complete"):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    cfg_ns = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc-nosensor",
        once=True,
        job_types=("transcribe",),
        tuning_mode="bounded",
        vram_limit_mib=6144,
        tuning_profile_path=unknown_store_path,
    )
    client_ns = WildStringWorkerClient(
        cfg_ns.server_url,
        cfg_ns.token,
        cfg_ns.worker_name,
        client=httpx.Client(transport=httpx.MockTransport(handler_no_sensor)),
    )
    assert (
        run_worker_loop(
            cfg_ns,
            client_ns,
            _StubCudaEngine(),
            WorkerRuntime("cuda:0", "bfloat16", 540.0, "cuda"),
        )
        == 0
    )
    assert not unknown_store_path.exists()
