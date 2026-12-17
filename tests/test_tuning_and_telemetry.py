"""Tests for Protocol v1 whitelisted telemetry and local hardware tuning policies."""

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
    "preference",
    "strategy",
    "prefetch",
    "idle_unload_sec",
    "chunk_target_sec",
    "vocal_cache_enabled",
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
    assert telem["tuning"]["preference"] == "auto"
    assert telem["tuning"]["strategy"] == "interactive"
    assert telem["tuning"]["vocal_cache_enabled"] is True
    assert telem["tuning"]["vram_limit_mib"] == 6144
    assert telem["tuning"]["wait_limit_sec"] == 45.0
    # Bounded wait_limit_sec=45s * (6.5 * 0.65 = 4.225x) = 190.1s -> interactive 180s
    assert telem["tuning"]["chunk_target_sec"] == 180.0
    serialized = json.dumps(telem)
    assert "wstw_" not in serialized
    assert "sensitive" not in serialized


def test_tuning_preferences_rtx5060_auto_wait_limit_and_no_last_good_lockin(
    tmp_path: Path,
) -> None:
    store = TuningProfileStore(tmp_path / "tuning_profiles.json")
    rt_cuda = WorkerRuntime("cuda:0", "bfloat16", 540.0, "cuda")
    rt_mps = WorkerRuntime("mps", "float16", 270.0, "cpu")
    rtx5060 = {
        "name": "NVIDIA GeForce RTX 5060 Laptop GPU",
        "used_mib": 1200,
        "total_mib": 8151,
    }
    other_gpu = {
        "name": "NVIDIA GeForce RTX 4090",
        "used_mib": 1000,
        "total_mib": 24576,
    }

    # 1) Verified RTX 5060 Laptop + MOSS bf16 + healthy VRAM -> batch (360s + prefetch, 120s idle)
    t_5060_auto = resolve_tuning(
        mode="auto",
        preference="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        engine_id="moss-hf",
        gpu_snapshot=rtx5060,
    )
    assert t_5060_auto.strategy == "batch"
    assert t_5060_auto.chunk_target_sec == 360.0
    assert t_5060_auto.prefetch is True
    assert t_5060_auto.idle_unload_sec == 120.0  # never extended to 300s!

    # 2) Same 5060 Laptop with wait_limit_sec=60s -> selects interactive (180s + prefetch)
    t_5060_w60 = resolve_tuning(
        mode="bounded",
        preference="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        wait_limit_sec=60.0,
        engine_id="moss-hf",
        field_sources={"wait_limit_sec": "cli"},
        gpu_snapshot=rtx5060,
    )
    assert t_5060_w60.strategy == "interactive"
    assert t_5060_w60.chunk_target_sec == 180.0
    assert t_5060_w60.prefetch is True

    # 3) Very tight wait_limit_sec=25s -> allows shorter than 180s (down to 60s floor)
    t_5060_w25 = resolve_tuning(
        mode="bounded",
        preference="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        wait_limit_sec=25.0,
        engine_id="moss-hf",
        field_sources={"wait_limit_sec": "cli"},
        gpu_snapshot=rtx5060,
    )
    assert t_5060_w25.strategy == "interactive"
    assert 60.0 <= t_5060_w25.chunk_target_sec < 180.0

    # 4) Unmeasured other GPU does NOT get blindly promoted; stays baseline (540s, prefetch=False)
    t_other_cold = resolve_tuning(
        mode="auto",
        preference="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        engine_id="moss-hf",
        gpu_snapshot=other_gpu,
    )
    assert t_other_cold.strategy == "baseline"
    assert t_other_cold.chunk_target_sec == 540.0
    assert t_other_cold.prefetch is False
    assert t_other_cold.idle_unload_sec == 120.0

    # 5) After >=2 valid transcribe samples on other GPU, auto adapts WITHOUT being locked by old last_good!
    fp_other = HardwareFingerprint(
        device="cuda:0",
        gpu_name="NVIDIA GeForce RTX 4090",
        gpu_total_mib=24576,
        engine_id="moss-hf",
        model_name="MOSS-Transcribe-Diarize",
        dtype="bfloat16",
    ).digest()
    record_job_outcome(
        store,
        fp_other,
        t_other_cold,
        job_type="transcribe",
        success=True,
        audio_duration_sec=300.0,
        wall_sec=45.0,
        peak_vram_mib=4800,
    )
    record_job_outcome(
        store,
        fp_other,
        t_other_cold,
        job_type="transcribe",
        success=True,
        audio_duration_sec=300.0,
        wall_sec=45.0,
        peak_vram_mib=4800,
    )
    # last_good has chunk=540, prefetch=False, yet auto promotes to batch (360s + prefetch) with measured source!
    t_other_adapted = resolve_tuning(
        mode="auto",
        preference="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        engine_id="moss-hf",
        gpu_snapshot=other_gpu,
        profile=store.get_profile(fp_other),
    )
    assert t_other_adapted.source == "measured"
    assert t_other_adapted.strategy == "batch"
    assert t_other_adapted.chunk_target_sec == 360.0
    assert t_other_adapted.prefetch is True

    # 6) Explicit preferences capped by device baseline (MPS baseline 270s) & manual prefetch=False wins
    t_mps_batch = resolve_tuning(
        mode="auto",
        preference="batch",
        runtime=rt_mps,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        field_sources={"tuning_preference": "cli", "prefetch": "cli"},
    )
    assert t_mps_batch.strategy == "batch"
    assert t_mps_batch.chunk_target_sec == 270.0  # capped by MPS baseline
    assert (
        t_mps_batch.prefetch is False
    )  # explicit --no-prefetch / WILDSTRING_WORKER_PREFETCH=0 wins!

    # 7) Manual chunk_target_sec yields strategy == "custom"
    t_custom = resolve_tuning(
        mode="auto",
        preference="interactive",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=240.0,
        field_sources={"chunk_target_sec": "cli", "tuning_preference": "cli"},
        engine_id="moss-hf",
        gpu_snapshot=rtx5060,
    )
    assert t_custom.strategy == "custom"
    assert t_custom.chunk_target_sec == 240.0
    assert t_custom.prefetch is True

    # 8) Remote moss-vllm MUST NOT match local RTX 5060 benchmark; native "hf" alias MUST match!
    t_vllm = resolve_tuning(
        mode="auto",
        preference="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        engine_id="moss-vllm",
        gpu_snapshot=rtx5060,
    )
    assert t_vllm.strategy == "baseline"
    assert t_vllm.chunk_target_sec == 540.0
    assert t_vllm.prefetch is False

    t_hf_alias = resolve_tuning(
        mode="auto",
        preference="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        engine_id="hf",
        gpu_snapshot=rtx5060,
    )
    assert t_hf_alias.strategy == "batch"
    assert t_hf_alias.chunk_target_sec == 360.0
    assert t_hf_alias.prefetch is True

    # 9) Tight VRAM on verified RTX 5060 NEVER lengthens 360s back up to 540s!
    rtx5060_tight = {
        "name": "NVIDIA GeForce RTX 5060 Laptop GPU",
        "used_mib": 5500,
        "total_mib": 8151,
    }
    t_5060_tight = resolve_tuning(
        mode="auto",
        preference="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        engine_id="moss-hf",
        gpu_snapshot=rtx5060_tight,
    )
    assert t_5060_tight.chunk_target_sec == 360.0
    assert t_5060_tight.prefetch is False
    assert t_5060_tight.idle_unload_sec == 60.0


def test_oom_never_enlarges_short_chunk_and_lyrics_success_keeps_transcribe_degradation(
    tmp_path: Path,
) -> None:
    store = TuningProfileStore(tmp_path / "oom_profiles.json")
    rt_cuda = WorkerRuntime("cuda:0", "bfloat16", 540.0, "cuda")
    fp = "fp-oom-test"

    # Short 60s chunk hitting OOM MUST NOT reverse-enlarge to 120s!
    t_short = resolve_tuning(
        mode="bounded",
        preference="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        wait_limit_sec=10.0,
        field_sources={"wait_limit_sec": "cli"},
    )
    assert t_short.chunk_target_sec == 60.0
    t_after_oom, degraded = record_job_outcome(
        store,
        fp,
        t_short,
        job_type="transcribe",
        success=False,
        oom=True,
    )
    assert degraded is True
    assert t_after_oom.chunk_target_sec == 60.0

    # Transcribe 360s OOM -> shrinks to 270s & marks degraded; subsequent lyrics success MUST NOT
    # clear transcribe degradation or overwrite transcribe last_good!
    fp2 = "fp-oom-lyrics"
    t_batch = resolve_tuning(
        mode="auto",
        preference="batch",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
    )
    assert t_batch.chunk_target_sec == 360.0
    t_deg, _ = record_job_outcome(
        store,
        fp2,
        t_batch,
        job_type="transcribe",
        success=False,
        oom=True,
    )
    assert t_deg.chunk_target_sec == 270.0
    assert store.get_profile(fp2)["degraded"] is True

    record_job_outcome(
        store,
        fp2,
        t_deg,
        job_type="lyrics_align",
        success=True,
        audio_duration_sec=200.0,
        wall_sec=10.0,
    )
    prof_after_lyrics = store.get_profile(fp2)
    assert prof_after_lyrics["degraded"] is True
    assert prof_after_lyrics["degraded_chunk_cap_sec"] == 270.0
    assert "last_good" not in prof_after_lyrics

    # Only a clean transcribe success clears degradation and records last_good
    record_job_outcome(
        store,
        fp2,
        t_deg,
        job_type="transcribe",
        success=True,
        audio_duration_sec=240.0,
        wall_sec=40.0,
    )
    prof_recovered = store.get_profile(fp2)
    assert prof_recovered["degraded"] is False
    assert prof_recovered["last_good"]["chunk_target_sec"] == 270.0


def test_oom_fallback_persists_without_fingerprint_and_effective_capabilities_reported(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Verify:
    1) Without GPU fingerprint (fp_key=None), OOM rollback persists in-memory across next boundary
       re-evaluation (and writes zero unknown-card file to disk).
    2) Podcast-only / --once nodes report actual effective vocal_cache_enabled=False and prefetch=False.
    """
    monkeypatch.setattr("wildstring_transcribe.worker.warm_gpu_telemetry", lambda _d: None)
    monkeypatch.setattr("wildstring_transcribe.worker.sample_gpu_telemetry", lambda _d: None)
    monkeypatch.setattr("wildstring_transcribe.tuning.sample_gpu_telemetry", lambda _d: None)

    pod_wav = _wav_bytes(2.0)
    claim_bodies: list[dict] = []
    stop_event = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/claim"):
            body = json.loads(request.read().decode("utf-8"))
            if body["capabilities"].get("prefetch_only") is True:
                return httpx.Response(204)
            claim_bodies.append(body)
            if len(claim_bodies) == 1:
                return httpx.Response(
                    200,
                    json={
                        "job_id": "job-oom-1",
                        "episode_id": "ep-oom-1",
                        "job_type": "transcribe",
                        "audio_fetch_mode": "nas_only",
                        "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-oom-1/audio",
                    },
                )
            stop_event.set()
            return httpx.Response(204)
        if path.endswith("/audio"):
            return httpx.Response(200, content=pod_wav, headers={"Content-Type": "audio/wav"})
        if path.endswith("/progress") or path.endswith("/fail"):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    class _OomBackend:
        backend_name = "hf"
        model_name = "MOSS-Transcribe-Diarize"

        def transcribe_chunk(self, _audio_path: Path, *, prompt: str, max_new_tokens: int):
            _ = (prompt, max_new_tokens)
            raise RuntimeError("CUDA out of memory")

        def unload(self) -> None:
            return None

    store_path = tmp_path / "never_written.json"
    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc-oom-nofp",
        once=False,
        poll_interval_sec=0.01,
        job_types=("transcribe",),  # No lyrics_align -> vocal_cache_enabled MUST be False!
        tuning_mode="auto",
        tuning_preference="batch",  # Starts at 360s + prefetch=True
        vocal_cache_enabled=True,
        tuning_field_sources={"tuning_preference": "cli"},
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
        _OomBackend(),
        WorkerRuntime("cuda:0", "bfloat16", 540.0, "cuda"),
        stop_event=stop_event,
        sleep_fn=lambda _s: None,
    )
    assert rc == 0
    assert len(claim_bodies) == 2
    assert not store_path.exists()

    # Claim 1: batch (360s + prefetch=True), vocal_cache_enabled=False (no lyrics configured!)
    t1 = claim_bodies[0]["telemetry"]["tuning"]
    assert t1["chunk_target_sec"] == 360.0
    assert t1["prefetch"] is True
    assert t1["vocal_cache_enabled"] is False

    # Claim 2 (after OOM + boundary re-evaluation with fp_key=None): OOM rollback MUST persist!
    t2 = claim_bodies[1]["telemetry"]["tuning"]
    assert t2["chunk_target_sec"] == 270.0
    assert t2["prefetch"] is False
    assert t2["idle_unload_sec"] == 60.0
    assert t2["vocal_cache_enabled"] is False

    # Also verify --once reports effective prefetch=False even under batch preference
    once_claims: list[dict] = []

    def handler_once(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/claim"):
            once_claims.append(json.loads(request.read().decode("utf-8")))
            return httpx.Response(204)
        return httpx.Response(404)

    cfg_once = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc-once",
        once=True,
        job_types=("transcribe",),
        tuning_mode="auto",
        tuning_preference="batch",
        tuning_field_sources={"tuning_preference": "cli"},
    )
    client_once = WildStringWorkerClient(
        cfg_once.server_url,
        cfg_once.token,
        cfg_once.worker_name,
        client=httpx.Client(transport=httpx.MockTransport(handler_once)),
    )
    assert (
        run_worker_loop(
            cfg_once,
            client_once,
            _OomBackend(),
            WorkerRuntime("cuda:0", "bfloat16", 540.0, "cuda"),
        )
        == 0
    )
    assert once_claims[0]["telemetry"]["tuning"]["prefetch"] is False
    assert once_claims[0]["telemetry"]["tuning"]["vocal_cache_enabled"] is False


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

    # Reuse measured profile on fp_a (1 sample isn't enough for auto promotion -> stays baseline)
    t_measured_1 = resolve_tuning(
        mode="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        profile=store.get_profile(fp_a),
    )
    assert t_measured_1.strategy == "baseline"
    assert t_measured_1.chunk_target_sec == 540.0  # never enlarged

    # Add 2nd sample -> sufficient valid samples -> auto promotes to batch (360s + prefetch) with measured source
    record_job_outcome(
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
    t_measured = resolve_tuning(
        mode="auto",
        runtime=rt_cuda,
        requested_prefetch=False,
        requested_idle_unload_sec=120.0,
        requested_chunk_target_sec=None,
        profile=store.get_profile(fp_a),
    )
    assert t_measured.source == "measured"
    assert t_measured.strategy == "batch"
    assert t_measured.chunk_target_sec == 360.0
    assert t_measured.prefetch is True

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
    assert t_clamped.chunk_target_sec <= 540.0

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
    assert t_manual.strategy == "custom"
    assert t_manual.prefetch is True
    assert t_manual.idle_unload_sec == 240.0
    assert t_manual.chunk_target_sec == 300.0

    # 4) Bounded mode with tight VRAM disables unlocked prefetch and tightens idle_unload_sec
    # measured RTF = 10x -> safe_rtf = 6.5x -> wait_limit_sec=30s -> 195s -> interactive 180s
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
        profile=store.get_profile(fp_a),
    )
    assert t_bounded.prefetch is False
    assert t_bounded.idle_unload_sec == 60.0
    assert t_bounded.strategy == "interactive"
    assert t_bounded.chunk_target_sec == 180.0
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
            if body["capabilities"].get("prefetch_only") is True:
                return httpx.Response(204)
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
    # - Matched RTX 5060 profile (with tight VRAM 3151 MiB free -> prefetch=False, idle_unload=60s)
    # - Uses moss-hf + RTX 5060 tight VRAM -> stays baseline (540s) with prefetch disabled
    c2 = claim_bodies[1]
    assert c2["telemetry"]["gpu"]["name"] == "NVIDIA GeForce RTX 5060 Laptop GPU"
    assert c2["telemetry"]["gpu"]["total_mib"] == 8151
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


def test_boundary_tuning_reaches_inference_and_prefetch_disable_preserves_claimed_lease(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Verify:
    1) Effective tuned chunk_target_sec is passed all the way into EngineContext.
    2) Disabling prefetch at a safe boundary (due to tight VRAM) NEVER drops an already-claimed
       prefetched lease — the prefetched job still drains and completes!
    """
    from wildstring_transcribe.schemas import EngineResult, TranscriptSegment

    gpu_state: dict[str, dict] = {
        "value": {
            "name": "NVIDIA GeForce RTX 5060 Laptop GPU",
            "utilization_pct": 10,
            "used_mib": 1000,
            "total_mib": 8151,
            "temperature_c": 42,
        }
    }
    monkeypatch.setattr("wildstring_transcribe.worker.warm_gpu_telemetry", lambda _d: None)
    monkeypatch.setattr(
        "wildstring_transcribe.worker.sample_gpu_telemetry",
        lambda _d: dict(gpu_state["value"]),
    )
    monkeypatch.setattr(
        "wildstring_transcribe.tuning.sample_gpu_telemetry",
        lambda _d: dict(gpu_state["value"]),
    )

    pod_wav = _wav_bytes(3.0)
    stop_event = threading.Event()
    prefetch_audio_served = threading.Event()
    seen_chunk_targets: list[float | None] = []
    completed: list[str] = []
    prefetch_claims = 0
    pod1_claimed = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal prefetch_claims, pod1_claimed
        path = request.url.path
        if path.endswith("/claim"):
            caps = json.loads(request.read().decode("utf-8"))["capabilities"]
            if caps.get("prefetch_only") is True:
                prefetch_claims += 1
                if prefetch_claims == 1:
                    return httpx.Response(
                        200,
                        json={
                            "job_id": "job-prefetched-kept",
                            "episode_id": "ep-pref",
                            "job_type": "transcribe",
                            "audio_fetch_mode": "nas_only",
                            "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-prefetched-kept/audio",
                            "lease_sec": 600,
                        },
                    )
                return httpx.Response(204)
            if not pod1_claimed:
                pod1_claimed = True
                return httpx.Response(
                    200,
                    json={
                        "job_id": "job-first",
                        "episode_id": "ep-first",
                        "job_type": "transcribe",
                        "audio_fetch_mode": "nas_only",
                        "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job-first/audio",
                        "lease_sec": 600,
                    },
                )
            stop_event.set()
            return httpx.Response(204)
        if path.endswith("/audio"):
            if "job-prefetched-kept" in path:
                prefetch_audio_served.set()
            return httpx.Response(200, content=pod_wav, headers={"Content-Type": "audio/wav"})
        if path.endswith("/progress"):
            return httpx.Response(200, json={"ok": True})
        if path.endswith("/complete"):
            jid = path.split("/")[-2]
            completed.append(jid)
            if jid == "job-first":
                # Simulate another app eating VRAM before next boundary -> disables new prefetch!
                gpu_state["value"] = {
                    "name": "NVIDIA GeForce RTX 5060 Laptop GPU",
                    "utilization_pct": 80,
                    "used_mib": 5500,
                    "total_mib": 8151,
                    "temperature_c": 66,
                }
            if len(completed) >= 2:
                stop_event.set()
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    class _CapturingMossEngine:
        engine_id = "moss-hf"
        model_name = "MOSS-Transcribe-Diarize"

        def transcribe(self, _wav: Path, _dur: float, context) -> EngineResult:
            import time

            seen_chunk_targets.append(context.chunk_target_sec)
            if context.progress_callback is not None:
                context.progress_callback("transcribing", 0, 1, 0.01)
            if context.job_id == "job-first" and prefetch_audio_served.wait(timeout=3.0):
                time.sleep(0.35)
            return EngineResult(
                segments=[
                    TranscriptSegment(
                        0.2, 2.0, "S01", "验证参数传入。", chunk=0, cluster_id="0:S01"
                    )
                ],
                transcription_model=self.model_name,
                backend_name=self.engine_id,
                total_chunks=1,
            )

        def unload(self) -> None:
            return None

    cfg = WorkerConfig(
        server_url="https://nas.example.com",
        token="tok",
        worker_name="pc-5060",
        once=False,
        poll_interval_sec=0.05,
        job_types=("transcribe",),
        tuning_mode="bounded",
        tuning_preference="auto",
        wait_limit_sec=60.0,
        tuning_field_sources={"tuning_mode": "cli", "wait_limit_sec": "cli"},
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
        _CapturingMossEngine(),
        WorkerRuntime("cuda:0", "bfloat16", 540.0, "cuda"),
        stop_event=stop_event,
        sleep_fn=lambda _s: None,
    )
    assert rc == 0
    # RTX 5060 + wait_limit_sec=60s -> interactive 180s reached EngineContext!
    assert seen_chunk_targets == [180.0, 180.0]
    # Already-claimed prefetched job STILL completed after VRAM tightened and disabled future prefetch!
    assert completed == ["job-first", "job-prefetched-kept"]
    assert prefetch_claims == 1


def test_worker_vocal_cache_reuses_stem_on_lyrics_edit_and_respects_disable(
    tmp_path: Path,
) -> None:
    import shutil

    from wildstring_transcribe.lyrics_align import AlignedLyricLine

    song_wav = _wav_bytes(3.0)

    def _run_two_lyrics_jobs(
        *, vocal_cache_enabled: bool, cache_dir: Path
    ) -> tuple[int, list[dict]]:
        sep_calls = 0
        completed_bodies: list[dict] = []
        claim_telem: list[dict] = []
        jobs = [
            {
                "job_id": "lyr-1",
                "track_id": "trk-same",
                "job_type": "lyrics_align",
                "audio_fetch_mode": "nas_only",
                "nas_audio_url": "/api/v1/tracks/trk-same/audio",
                "lyrics_text": "原版第一句歌词",
                "lyrics_line_ids": ["id-1"],
                "lyrics_lead_ms": 0,
            },
            {
                "job_id": "lyr-2",
                "track_id": "trk-same",
                "job_type": "lyrics_align",
                "audio_fetch_mode": "nas_only",
                "nas_audio_url": "/api/v1/tracks/trk-same/audio",
                "lyrics_text": "修改后的第一句歌词",
                "lyrics_line_ids": ["id-1-edited"],
                "lyrics_lead_ms": 0,
            },
        ]
        stop_event = threading.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/claim"):
                claim_telem.append(json.loads(request.read().decode("utf-8"))["telemetry"])
                if jobs:
                    return httpx.Response(200, json=jobs.pop(0))
                stop_event.set()
                return httpx.Response(204)
            if path.endswith("/audio"):
                return httpx.Response(200, content=song_wav, headers={"Content-Type": "audio/wav"})
            if path.endswith("/progress"):
                return httpx.Response(200, json={"ok": True})
            if path.endswith("/complete"):
                completed_bodies.append(json.loads(request.read().decode("utf-8")))
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(404)

        class _CountingSep:
            separator_id = "demucs"
            model_name = "htdemucs"

            def separate_vocals(self, audio_path: Path, out_wav16k: Path, work_dir: Path) -> Path:
                nonlocal sep_calls
                _ = work_dir
                sep_calls += 1
                out_wav16k.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(audio_path, out_wav16k)
                return out_wav16k

            def unload(self) -> None:
                return None

        class _Align:
            aligner_id = "stub"

            def align(self, _wav: Path, lines, **_kw):
                return (
                    [
                        AlignedLyricLine(
                            text=ln.display_text,
                            time_ms=500,
                            end_ms=2000,
                            confidence=0.95,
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
            token="tok",
            worker_name="pc-vcache",
            once=False,
            poll_interval_sec=0.01,
            job_types=("lyrics_align",),
            vocal_cache_enabled=vocal_cache_enabled,
            vocal_cache_dir=cache_dir,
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
            None,
            WorkerRuntime("cpu", "float32", 180.0, "cpu"),
            lyrics_separator=_CountingSep(),
            lyrics_aligner=_Align(),
            stop_event=stop_event,
            sleep_fn=lambda _s: None,
        )
        assert rc == 0
        assert all(t["tuning"]["vocal_cache_enabled"] is vocal_cache_enabled for t in claim_telem)
        return sep_calls, completed_bodies

    # Enabled: 2nd job with edited lyrics on same audio reuses cached vocal stem (1 separation)
    calls_on, bodies_on = _run_two_lyrics_jobs(
        vocal_cache_enabled=True, cache_dir=tmp_path / "vcache_on"
    )
    assert calls_on == 1
    assert bodies_on[0]["lyrics_result"]["metrics"]["vocal_cache_hit"] is False
    assert bodies_on[1]["lyrics_result"]["metrics"]["vocal_cache_hit"] is True
    assert bodies_on[1]["lyrics_result"]["bundle"]["lines"][0]["text"] == "修改后的第一句歌词"

    # Disabled: 2nd job does NOT reuse vocal stem (2 separations)
    calls_off, bodies_off = _run_two_lyrics_jobs(
        vocal_cache_enabled=False, cache_dir=tmp_path / "vcache_off"
    )
    assert calls_off == 2
    assert bodies_off[0]["lyrics_result"]["metrics"]["vocal_cache_hit"] is False
    assert bodies_off[1]["lyrics_result"]["metrics"]["vocal_cache_hit"] is False
