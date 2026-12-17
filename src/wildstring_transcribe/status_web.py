"""Zero-dependency local read-only HTTP status dashboard for WildString Worker."""

from __future__ import annotations

import datetime
import json
import logging
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from wildstring_transcribe import PROTOCOL_VERSION, __version__

LOGGER = logging.getLogger(__name__)
_TOKEN_REDACT_RE = re.compile(r"\bwstw_[A-Za-z0-9_-]{6,}\b")
_GPU_CACHE_LOCK = threading.Lock()
_GPU_CACHE: dict[int, tuple[float, dict[str, Any] | None]] = {}
_GPU_REFRESH_IN_FLIGHT: set[int] = set()
_GPU_CACHE_TTL_SEC = 5.0
_GPU_CACHE_MAX_AGE_SEC = 30.0
_NVIDIA_SMI_TIMEOUT_SEC = 4.0


def _utc_iso_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def _redact_secrets(text: str) -> str:
    return _TOKEN_REDACT_RE.sub("wstw_***", text)


def _sanitize_server_url(server_url: str) -> str:
    parts = urllib.parse.urlsplit(server_url)
    if not parts.scheme or not parts.hostname:
        return server_url
    host = parts.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = f":{parts.port}" if parts.port is not None else ""
    return f"{parts.scheme}://{host}{port}"


def _parse_cuda_index(device: str) -> int:
    if ":" in device:
        try:
            return max(0, int(device.split(":", 1)[1]))
        except ValueError:
            return 0
    return 0


def _parse_optional_int(raw: str) -> int | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "NONE"}:
        return None
    try:
        return int(round(float(cleaned)))
    except ValueError:
        return None


def _parse_nvidia_smi_csv(output: str) -> dict[str, Any] | None:
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 4:
            continue
        name = parts[0]
        util = _parse_optional_int(parts[1])
        used_mib = _parse_optional_int(parts[2])
        total_mib = _parse_optional_int(parts[3])
        temp_c = _parse_optional_int(parts[4]) if len(parts) >= 5 else None
        return {
            "name": name,
            "utilization_pct": util,
            "used_mib": used_mib,
            "total_mib": total_mib,
            "temperature_c": temp_c,
        }
    return None


def _run_nvidia_smi_subprocess(device_idx: int) -> dict[str, Any] | None:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                f"--id={device_idx}",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=_NVIDIA_SMI_TIMEOUT_SEC,
            check=False,
        )
        if proc.returncode == 0:
            return _parse_nvidia_smi_csv(proc.stdout)
    except (OSError, subprocess.SubprocessError):
        # Best-effort telemetry only; fall back gracefully when nvidia-smi is unavailable.
        return None
    return None


def _trigger_nvidia_smi_refresh(device_idx: int) -> None:
    with _GPU_CACHE_LOCK:
        if device_idx in _GPU_REFRESH_IN_FLIGHT:
            return
        _GPU_REFRESH_IN_FLIGHT.add(device_idx)

    def _worker() -> None:
        try:
            result = _run_nvidia_smi_subprocess(device_idx)
            ts = time.monotonic()
            with _GPU_CACHE_LOCK:
                _GPU_CACHE[device_idx] = (ts, dict(result) if result is not None else None)
        finally:
            with _GPU_CACHE_LOCK:
                _GPU_REFRESH_IN_FLIGHT.discard(device_idx)

    thread = threading.Thread(
        target=_worker,
        name=f"gpu-telemetry-{device_idx}",
        daemon=True,
    )
    thread.start()


def _query_nvidia_smi(device_idx: int, *, allow_blocking: bool = False) -> dict[str, Any] | None:
    now = time.monotonic()
    with _GPU_CACHE_LOCK:
        cached = _GPU_CACHE.get(device_idx)
        if cached is not None:
            age = now - cached[0]
            if age < _GPU_CACHE_TTL_SEC:
                return dict(cached[1]) if cached[1] is not None else None
            if not allow_blocking:
                stale_ok = (
                    dict(cached[1])
                    if (cached[1] is not None and age <= _GPU_CACHE_MAX_AGE_SEC)
                    else None
                )
            else:
                stale_ok = None
        else:
            stale_ok = None

    if not allow_blocking:
        # Never block critical claim/progress paths waiting on cold nvidia-smi wakeups.
        _trigger_nvidia_smi_refresh(device_idx)
        return stale_ok

    result = _run_nvidia_smi_subprocess(device_idx)
    with _GPU_CACHE_LOCK:
        _GPU_CACHE[device_idx] = (time.monotonic(), dict(result) if result is not None else None)
    return result


def warm_gpu_telemetry(device: str) -> None:
    """Kick off a non-blocking background GPU sample so warm data is ready without blocking startup."""
    if not device.startswith("cuda"):
        return
    _trigger_nvidia_smi_refresh(_parse_cuda_index(device))


_GPU_TELEMETRY_NUMERIC_KEYS: tuple[str, ...] = (
    "utilization_pct",
    "used_mib",
    "total_mib",
    "temperature_c",
    "allocated_mib",
    "reserved_mib",
    "peak_mib",
)


def sample_gpu_telemetry(device: str, *, allow_blocking: bool = False) -> dict[str, Any] | None:
    """Return bounded, cached, non-blocking whitelisted GPU telemetry or None.

    Never imports heavy ML modules (such as ``torch``) and never initializes a CUDA context.
    """
    raw = _read_gpu_snapshot(device, allow_blocking=allow_blocking)
    if not raw:
        return None
    out: dict[str, Any] = {}
    name = raw.get("name")
    if isinstance(name, str) and name.strip():
        out["name"] = name.strip()[:128]
    for key in _GPU_TELEMETRY_NUMERIC_KEYS:
        val = raw.get(key)
        if isinstance(val, bool) or val is None:
            continue
        if isinstance(val, (int, float)):
            out[key] = int(round(float(val)))
    return out or None


def _read_gpu_snapshot(device: str, *, allow_blocking: bool = False) -> dict[str, Any] | None:
    """Combine cached nvidia-smi telemetry with already-initialized PyTorch CUDA stats."""
    if not device.startswith("cuda"):
        return None
    dev_idx = _parse_cuda_index(device)
    snapshot: dict[str, Any] = {}

    smi = _query_nvidia_smi(dev_idx, allow_blocking=allow_blocking)
    if smi is not None:
        snapshot.update(smi)

    # Read PyTorch CUDA counters ONLY if torch is already imported AND its CUDA context is live.
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "cuda"):
        try:
            is_init_fn = getattr(torch_mod.cuda, "is_initialized", None)
            cuda_live = bool(is_init_fn()) if callable(is_init_fn) else False
            if cuda_live and torch_mod.cuda.is_available():
                props = torch_mod.cuda.get_device_properties(dev_idx)
                snapshot.setdefault("name", str(props.name))
                snapshot["allocated_mib"] = int(
                    round(torch_mod.cuda.memory_allocated(dev_idx) / (1024 * 1024))
                )
                snapshot["reserved_mib"] = int(
                    round(torch_mod.cuda.memory_reserved(dev_idx) / (1024 * 1024))
                )
                snapshot["peak_mib"] = int(
                    round(torch_mod.cuda.max_memory_allocated(dev_idx) / (1024 * 1024))
                )
                snapshot.setdefault("total_mib", int(round(props.total_memory / (1024 * 1024))))
        except Exception:
            # Best-effort telemetry only; never break status rendering.
            LOGGER.debug("PyTorch CUDA memory telemetry unavailable", exc_info=True)

    if not snapshot:
        return None
    return snapshot


class _StatusLogHandler(logging.Handler):
    """Capture wildstring_transcribe log records into the status ring buffer."""

    def __init__(self, tracker: WorkerStatusTracker) -> None:
        super().__init__(level=logging.INFO)
        self._tracker = tracker

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = _redact_secrets(record.getMessage())
            self._tracker.append_log(
                level=record.levelname,
                logger_name=record.name,
                message=msg,
            )
        except Exception:
            # Never propagate logging errors into worker execution.
            return


class WorkerStatusTracker:
    """Thread-safe runtime state tracker exposed by the read-only local status server."""

    def __init__(
        self,
        *,
        worker_name: str,
        server_url: str,
        job_types: tuple[str, ...],
        engine_id: str | None,
        device: str,
        dtype: str,
        voiceprint_model: str | None,
        poll_interval_sec: float,
        idle_unload_sec: float,
        max_logs: int = 200,
        max_history: int = 30,
    ) -> None:
        self._lock = threading.Lock()
        self._started_mono = time.monotonic()
        self._started_at = _utc_iso_now()
        self._worker_name = worker_name
        self._server_url = _sanitize_server_url(server_url)
        self._job_types = list(job_types)
        self._engine_id = engine_id
        self._device = device
        self._dtype = dtype
        self._voiceprint_model = voiceprint_model
        self._poll_interval_sec = float(poll_interval_sec)
        self._idle_unload_sec = float(idle_unload_sec)

        self._state = "starting"
        self._poll_count = 0
        self._last_poll_at: str | None = None
        self._consecutive_errors = 0
        self._last_error: str | None = None
        self._models_loaded = False
        self._last_active_mono = self._started_mono
        self._current_job: dict[str, Any] | None = None
        self._current_job_mono: float | None = None
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._logs: deque[dict[str, str]] = deque(maxlen=max_logs)

    def attach_logger(self, logger_name: str = "wildstring_transcribe") -> logging.Handler:
        handler = _StatusLogHandler(self)
        logging.getLogger(logger_name).addHandler(handler)
        return handler

    def detach_logger(
        self,
        handler: logging.Handler,
        logger_name: str = "wildstring_transcribe",
    ) -> None:
        logging.getLogger(logger_name).removeHandler(handler)

    def append_log(self, *, level: str, logger_name: str, message: str) -> None:
        entry = {
            "time": _utc_iso_now(),
            "level": level,
            "logger": logger_name,
            "message": message,
        }
        with self._lock:
            self._logs.append(entry)

    def mark_idle(self) -> None:
        with self._lock:
            self._state = "idle"
            self._poll_count += 1
            self._last_poll_at = _utc_iso_now()
            self._consecutive_errors = 0
            self._last_error = None
            self._current_job = None
            self._current_job_mono = None

    def mark_claim_error(self, error: str, consecutive: int) -> None:
        with self._lock:
            self._state = "reconnecting"
            self._poll_count += 1
            self._last_poll_at = _utc_iso_now()
            self._consecutive_errors = int(consecutive)
            self._last_error = _redact_secrets(str(error))[:500]
            self._current_job = None
            self._current_job_mono = None

    def mark_job_claimed(
        self,
        *,
        job_id: str,
        episode_id: str | None,
        job_type: str,
        fetch_mode: str,
        audio_duration_sec: float | None,
    ) -> None:
        now_mono = time.monotonic()
        with self._lock:
            self._state = "running"
            self._poll_count += 1
            self._last_poll_at = _utc_iso_now()
            self._consecutive_errors = 0
            self._last_error = None
            self._models_loaded = True
            self._last_active_mono = now_mono
            self._current_job_mono = now_mono
            self._current_job = {
                "job_id": job_id,
                "episode_id": episode_id,
                "job_type": job_type,
                "fetch_mode": fetch_mode,
                "audio_source": None,
                "downloaded_bytes": None,
                "audio_duration_sec": audio_duration_sec,
                "stage": "downloading",
                "chunk": 0,
                "total_chunks": 0,
                "started_at": _utc_iso_now(),
            }

    def mark_job_downloaded(self, *, audio_source: str, downloaded_bytes: int) -> None:
        with self._lock:
            if self._current_job is not None:
                self._current_job["audio_source"] = audio_source
                self._current_job["downloaded_bytes"] = int(downloaded_bytes)

    def mark_job_progress(self, *, stage: str, chunk: int, total_chunks: int) -> None:
        with self._lock:
            if self._current_job is not None:
                self._current_job["stage"] = stage
                self._current_job["chunk"] = int(chunk)
                self._current_job["total_chunks"] = int(total_chunks)

    def mark_job_finished(
        self,
        *,
        status: str,
        segments: int = 0,
        clusters: int = 0,
        cue_seeds: int = 0,
        elapsed_sec: float | None = None,
        rtf: float | None = None,
        audio_source: str | None = None,
        error: str | None = None,
    ) -> None:
        now_mono = time.monotonic()
        with self._lock:
            job = self._current_job or {}
            computed_elapsed = (
                elapsed_sec
                if elapsed_sec is not None
                else (
                    round(now_mono - self._current_job_mono, 2)
                    if self._current_job_mono is not None
                    else 0.0
                )
            )
            self._history.appendleft(
                {
                    "job_id": job.get("job_id"),
                    "episode_id": job.get("episode_id"),
                    "job_type": job.get("job_type"),
                    "status": status,
                    "segments": int(segments),
                    "clusters": int(clusters),
                    "cue_seeds": int(cue_seeds),
                    "elapsed_sec": round(float(computed_elapsed), 2),
                    "rtf": round(float(rtf), 2) if rtf is not None else None,
                    "audio_source": audio_source or job.get("audio_source"),
                    "finished_at": _utc_iso_now(),
                    "error": _redact_secrets(error)[:500] if error else None,
                }
            )
            self._current_job = None
            self._current_job_mono = None
            self._last_active_mono = now_mono
            self._state = "idle"

    def mark_models_unloaded(self) -> None:
        with self._lock:
            self._models_loaded = False

    def set_idle_unload_sec(self, idle_unload_sec: float) -> None:
        with self._lock:
            self._idle_unload_sec = float(idle_unload_sec)

    def telemetry_state(self) -> tuple[bool, str | None]:
        """Return thread-safe ``(models_loaded, active_job_id)`` without touching HTTP state."""
        with self._lock:
            active_id = (
                str(self._current_job["job_id"])
                if (self._current_job is not None and self._current_job.get("job_id"))
                else None
            )
            return bool(self._models_loaded), active_id

    def mark_stopped(self) -> None:
        with self._lock:
            self._state = "stopped"
            self._models_loaded = False
            self._current_job = None
            self._current_job_mono = None

    def snapshot(self) -> dict[str, Any]:
        now_mono = time.monotonic()
        with self._lock:
            current_job: dict[str, Any] | None = None
            if self._current_job is not None:
                current_job = dict(self._current_job)
                elapsed = (
                    max(0.0, now_mono - self._current_job_mono)
                    if self._current_job_mono is not None
                    else 0.0
                )
                current_job["elapsed_sec"] = round(elapsed, 1)
                done = int(current_job.get("chunk") or 0)
                total = int(current_job.get("total_chunks") or 0)
                if done > 0 and total > done and elapsed > 0:
                    current_job["eta_sec"] = round((elapsed / done) * (total - done), 1)
                else:
                    current_job["eta_sec"] = None

            unload_in_sec: float | None = None
            if self._models_loaded and self._current_job is None and self._idle_unload_sec > 0:
                remaining = self._idle_unload_sec - (now_mono - self._last_active_mono)
                unload_in_sec = round(max(0.0, remaining), 1)

            return {
                "ok": self._state != "stopped",
                "worker_name": self._worker_name,
                "server_url": self._server_url,
                "version": __version__,
                "protocol_version": PROTOCOL_VERSION,
                "state": self._state,
                "started_at": self._started_at,
                "uptime_sec": round(max(0.0, now_mono - self._started_mono), 1),
                "poll_interval_sec": self._poll_interval_sec,
                "poll_count": self._poll_count,
                "last_poll_at": self._last_poll_at,
                "consecutive_errors": self._consecutive_errors,
                "last_error": self._last_error,
                "capabilities": {
                    "job_types": list(self._job_types),
                    "engine": self._engine_id,
                    "device": self._device,
                    "dtype": self._dtype,
                    "voiceprint_model": self._voiceprint_model,
                },
                "models_loaded": self._models_loaded,
                "idle_unload_sec": self._idle_unload_sec,
                "unload_in_sec": unload_in_sec,
                "gpu": _read_gpu_snapshot(self._device),
                "current_job": current_job,
                "history": list(self._history),
                "logs": list(self._logs),
            }


_DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>WildString Transcribe Worker</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --border: #e4e7ec;
      --text: #101828;
      --muted: #667085;
      --accent: #0f766e;
      --ok: #15803d;
      --warn: #b45309;
      --err: #b91c1c;
      --bar-bg: #e5e7eb;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0b0f14;
        --panel: #131922;
        --border: #232d3b;
        --text: #f3f4f6;
        --muted: #94a3b8;
        --accent: #2dd4bf;
        --ok: #4ade80;
        --warn: #fbbf24;
        --err: #f87171;
        --bar-bg: #1e293b;
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.5;
    }
    .wrap { max-width: 1080px; margin: 0 auto; display: grid; gap: 16px; }
    header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 12px; padding: 16px 20px; background: var(--panel);
      border: 1px solid var(--border); border-radius: 12px;
    }
    .title { display: flex; align-items: center; gap: 10px; font-size: 18px; font-weight: 600; }
    .badge {
      display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px;
      border-radius: 999px; font-size: 12px; font-weight: 600; font-family: var(--mono);
      border: 1px solid var(--border);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
    .state-idle .dot { background: var(--ok); }
    .state-running .dot { background: var(--accent); }
    .state-reconnecting .dot { background: var(--warn); }
    .state-stopped .dot { background: var(--err); }
    .controls { display: flex; align-items: center; gap: 10px; color: var(--muted); font-size: 12px; }
    button {
      background: transparent; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 5px 10px; cursor: pointer; font-size: 12px;
    }
    button:hover { border-color: var(--accent); }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; }
    .card {
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
      padding: 14px 16px;
    }
    .card h2 {
      margin: 0 0 10px; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em;
      color: var(--muted);
    }
    .metric { font-size: 20px; font-weight: 600; font-family: var(--mono); font-variant-numeric: tabular-nums; }
    .sub { color: var(--muted); font-size: 12px; margin-top: 4px; font-family: var(--mono); overflow-wrap: anywhere; }
    .bar { height: 8px; background: var(--bar-bg); border-radius: 999px; overflow: hidden; margin-top: 10px; }
    .bar-fill { height: 100%; background: var(--accent); width: 0%; transition: width 0.25s ease; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; font-family: var(--mono); }
    th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .logs {
      max-height: 340px; overflow-y: auto; font-family: var(--mono); font-size: 12px;
      white-space: pre-wrap; word-break: break-word; display: grid; gap: 4px;
    }
    .log-row { display: grid; grid-template-columns: 82px 62px 1fr; gap: 8px; }
    .lvl-WARNING { color: var(--warn); }
    .lvl-ERROR { color: var(--err); }
    .muted { color: var(--muted); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="title">
        <span id="worker-name">WildString Worker</span>
        <span id="state-badge" class="badge"><span class="dot"></span><span id="state-text">loading</span></span>
      </div>
      <div class="controls">
        <span id="meta-line"></span>
        <button id="toggle-btn" type="button">Pause refresh</button>
      </div>
    </header>

    <section class="grid">
      <div class="card">
        <h2>Server &amp; Polling</h2>
        <div class="metric" id="poll-count">-</div>
        <div class="sub" id="server-url">-</div>
        <div class="sub" id="last-poll">-</div>
      </div>
      <div class="card">
        <h2>Engine &amp; Model</h2>
        <div class="metric" id="model-state">-</div>
        <div class="sub" id="engine-info">-</div>
        <div class="sub" id="voiceprint-info">-</div>
      </div>
      <div class="card">
        <h2>GPU / VRAM</h2>
        <div class="metric" id="gpu-mem">-</div>
        <div class="bar"><div class="bar-fill" id="gpu-util-bar"></div></div>
        <div class="bar" style="margin-top:6px"><div class="bar-fill" id="gpu-bar"></div></div>
        <div class="sub" id="gpu-name">-</div>
      </div>
      <div class="card">
        <h2>Uptime</h2>
        <div class="metric" id="uptime">-</div>
        <div class="sub" id="job-types">-</div>
        <div class="sub" id="last-error"></div>
      </div>
    </section>

    <section class="card">
      <h2>Current Job</h2>
      <div id="job-empty" class="muted">Idle — waiting for transcription jobs.</div>
      <div id="job-active" style="display:none">
        <div class="metric" id="job-stage">-</div>
        <div class="bar"><div class="bar-fill" id="job-bar"></div></div>
        <div class="sub" id="job-meta">-</div>
      </div>
    </section>

    <section class="card">
      <h2>Recent Jobs</h2>
      <div id="history-empty" class="muted">No completed jobs since startup.</div>
      <table id="history-table" style="display:none">
        <thead>
          <tr><th>Finished</th><th>Job</th><th>Status</th><th>Source</th><th>Segments</th><th>Elapsed</th><th>RTF</th></tr>
        </thead>
        <tbody id="history-body"></tbody>
      </table>
    </section>

    <section class="card">
      <h2>Recent Logs</h2>
      <div class="logs" id="logs"></div>
    </section>
  </div>

  <script>
    let paused = false;
    const $ = (id) => document.getElementById(id);

    function fmtDur(sec) {
      if (sec == null || !isFinite(sec)) return "-";
      const s = Math.max(0, Math.round(sec));
      const h = Math.floor(s / 3600);
      const m = Math.floor((s % 3600) / 60);
      const r = s % 60;
      const pad = (n) => String(n).padStart(2, "0");
      return h > 0 ? `${pad(h)}:${pad(m)}:${pad(r)}` : `${pad(m)}:${pad(r)}`;
    }

    function fmtTime(iso) {
      if (!iso) return "-";
      try {
        return new Date(iso).toLocaleTimeString([], { hour12: false });
      } catch {
        return iso;
      }
    }

    function render(data) {
      $("worker-name").textContent = data.worker_name || "WildString Worker";
      const badge = $("state-badge");
      badge.className = `badge state-${data.state || "idle"}`;
      $("state-text").textContent = data.state || "unknown";
      $("meta-line").textContent = `v${data.version} · proto v${data.protocol_version}`;

      $("poll-count").textContent = `${data.poll_count} polls`;
      $("server-url").textContent = data.server_url || "-";
      $("last-poll").textContent = `last: ${fmtTime(data.last_poll_at)} (every ${data.poll_interval_sec}s)`;

      const caps = data.capabilities || {};
      if (data.models_loaded) {
        $("model-state").textContent = data.unload_in_sec != null
          ? `Loaded (unload ${fmtDur(data.unload_in_sec)})`
          : "Loaded (active)";
      } else {
        $("model-state").textContent = "Unloaded";
      }
      $("engine-info").textContent = `${caps.engine || "none"} · ${caps.device || "-"}/${caps.dtype || "-"}`;
      $("voiceprint-info").textContent = `vp: ${caps.voiceprint_model || "disabled"}`;

      if (data.gpu) {
        const used = data.gpu.used_mib != null ? data.gpu.used_mib : data.gpu.allocated_mib;
        const total = data.gpu.total_mib;
        const vramPct = total > 0 && used != null ? Math.min(100, Math.round((used / total) * 100)) : 0;
        const util = data.gpu.utilization_pct;
        const headline = [];
        if (util != null) headline.push(`GPU ${util}%`);
        if (used != null && total != null) headline.push(`${used}/${total} MiB`);
        $("gpu-mem").textContent = headline.length ? headline.join(" · ") : (caps.device || "cuda");
        $("gpu-util-bar").style.width = util != null ? `${Math.min(100, Math.max(0, util))}%` : "0%";
        $("gpu-bar").style.width = `${vramPct}%`;
        const details = [data.gpu.name || caps.device];
        if (data.gpu.temperature_c != null) details.push(`${data.gpu.temperature_c}°C`);
        if (data.gpu.allocated_mib != null) details.push(`proc ${data.gpu.allocated_mib} MiB`);
        if (data.gpu.peak_mib != null) details.push(`peak ${data.gpu.peak_mib} MiB`);
        $("gpu-name").textContent = details.filter(Boolean).join(" · ");
      } else {
        $("gpu-mem").textContent = caps.device || "cpu";
        $("gpu-util-bar").style.width = "0%";
        $("gpu-bar").style.width = "0%";
        $("gpu-name").textContent = "No CUDA telemetry available";
      }

      $("uptime").textContent = fmtDur(data.uptime_sec);
      $("job-types").textContent = `types: ${(caps.job_types || []).join(", ")}`;
      $("last-error").textContent = data.last_error ? `err(${data.consecutive_errors}): ${data.last_error}` : "";

      const job = data.current_job;
      if (job) {
        $("job-empty").style.display = "none";
        $("job-active").style.display = "block";
        const pct = job.total_chunks > 0 ? Math.min(100, Math.round((job.chunk / job.total_chunks) * 100)) : 0;
        const progressLabel = job.total_chunks > 0 ? `${job.stage} · chunk ${job.chunk}/${job.total_chunks} (${pct}%)` : job.stage;
        $("job-stage").textContent = progressLabel;
        $("job-bar").style.width = `${pct}%`;
        const parts = [
          `job=${job.job_id}`,
          job.episode_id ? `ep=${job.episode_id}` : null,
          job.audio_source ? `src=${job.audio_source}` : `mode=${job.fetch_mode}`,
          job.audio_duration_sec ? `audio=${fmtDur(job.audio_duration_sec)}` : null,
          `elapsed=${fmtDur(job.elapsed_sec)}`,
          job.eta_sec != null ? `eta~${fmtDur(job.eta_sec)}` : null,
        ].filter(Boolean);
        $("job-meta").textContent = parts.join(" · ");
      } else {
        $("job-empty").style.display = "block";
        $("job-active").style.display = "none";
      }

      const history = data.history || [];
      if (history.length === 0) {
        $("history-empty").style.display = "block";
        $("history-table").style.display = "none";
      } else {
        $("history-empty").style.display = "none";
        $("history-table").style.display = "table";
        const tbody = $("history-body");
        tbody.replaceChildren();
        for (const item of history) {
          const tr = document.createElement("tr");
          const cells = [
            fmtTime(item.finished_at),
            (item.job_id || "-").slice(0, 12),
            item.status || "-",
            item.audio_source || "-",
            String(item.segments ?? 0),
            fmtDur(item.elapsed_sec),
            item.rtf != null ? `${item.rtf}x` : "-",
          ];
          for (const val of cells) {
            const td = document.createElement("td");
            td.textContent = val;
            tr.appendChild(td);
          }
          tbody.appendChild(tr);
        }
      }

      const logsEl = $("logs");
      const atBottom = logsEl.scrollHeight - logsEl.scrollTop - logsEl.clientHeight < 30;
      logsEl.replaceChildren();
      for (const row of (data.logs || []).slice(-120)) {
        const div = document.createElement("div");
        div.className = `log-row lvl-${row.level || "INFO"}`;
        const t = document.createElement("span");
        t.className = "muted";
        t.textContent = fmtTime(row.time);
        const l = document.createElement("span");
        l.textContent = row.level || "INFO";
        const m = document.createElement("span");
        m.textContent = row.message || "";
        div.append(t, l, m);
        logsEl.appendChild(div);
      }
      if (atBottom) logsEl.scrollTop = logsEl.scrollHeight;
    }

    async function refresh() {
      if (paused) return;
      try {
        const resp = await fetch("/api/status", { cache: "no-store" });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        render(await resp.json());
      } catch (err) {
        $("state-text").textContent = "offline";
        $("last-error").textContent = String(err);
      }
    }

    $("toggle-btn").addEventListener("click", () => {
      paused = !paused;
      $("toggle-btn").textContent = paused ? "Resume refresh" : "Pause refresh";
      if (!paused) refresh();
    });

    refresh();
    setInterval(refresh, 2000);
  </script>
</body>
</html>
"""


class StatusWebServer:
    """Background ThreadingHTTPServer serving /, /api/status, and /healthz."""

    def __init__(self, tracker: WorkerStatusTracker, *, host: str = "127.0.0.1", port: int = 8765):
        self._tracker = tracker
        self._host = host
        self._requested_port = int(port)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self._requested_port

    @property
    def url(self) -> str:
        host_display = f"[{self._host}]" if ":" in self._host else self._host
        return f"http://{host_display}:{self.port}"

    def start(self) -> None:
        tracker = self._tracker
        html_bytes = _DASHBOARD_HTML.encode("utf-8")

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                # Silence per-poll HTTP access logs on stderr.
                return

            def _send_bytes(
                self,
                status: HTTPStatus,
                body: bytes,
                content_type: str,
                *,
                head_only: bool = False,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)

            def _dispatch(self, *, head_only: bool) -> None:
                path = urllib.parse.urlsplit(self.path).path
                if path in {"/", "/index.html"}:
                    self._send_bytes(
                        HTTPStatus.OK,
                        html_bytes,
                        "text/html; charset=utf-8",
                        head_only=head_only,
                    )
                    return
                if path == "/healthz":
                    snap = tracker.snapshot()
                    body = json.dumps(
                        {
                            "ok": snap["ok"],
                            "state": snap["state"],
                            "worker_name": snap["worker_name"],
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                    self._send_bytes(
                        HTTPStatus.OK,
                        body,
                        "application/json; charset=utf-8",
                        head_only=head_only,
                    )
                    return
                if path == "/api/status":
                    body = json.dumps(tracker.snapshot(), ensure_ascii=False).encode("utf-8")
                    self._send_bytes(
                        HTTPStatus.OK,
                        body,
                        "application/json; charset=utf-8",
                        head_only=head_only,
                    )
                    return
                self._send_bytes(
                    HTTPStatus.NOT_FOUND,
                    b'{"error":"not_found"}',
                    "application/json; charset=utf-8",
                    head_only=head_only,
                )

            def do_GET(self) -> None:
                self._dispatch(head_only=False)

            def do_HEAD(self) -> None:
                self._dispatch(head_only=True)

        httpd = ThreadingHTTPServer((self._host, self._requested_port), _Handler)
        httpd.daemon_threads = True
        self._httpd = httpd
        self._thread = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.5},
            name="worker-status-web",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
