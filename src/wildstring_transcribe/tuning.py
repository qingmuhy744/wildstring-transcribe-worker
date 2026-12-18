"""Local hardware-aware worker tuning profiles and whitelisted telemetry builders."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wildstring_transcribe import __version__
from wildstring_transcribe.runtime import WorkerRuntime, default_cache_dir
from wildstring_transcribe.status_web import sample_gpu_telemetry

LOGGER = logging.getLogger(__name__)

TUNING_MODES: tuple[str, ...] = ("auto", "bounded", "fixed")
TUNING_PREFERENCES: tuple[str, ...] = ("auto", "batch", "interactive")
TUNING_STRATEGIES: tuple[str, ...] = ("baseline", "batch", "interactive", "custom")
TUNING_SOURCES: tuple[str, ...] = ("default", "file", "env", "cli", "measured")
_SOURCE_PRIORITY: dict[str, int] = {
    "default": 0,
    "measured": 1,
    "file": 2,
    "env": 3,
    "cli": 4,
}

# Strategy targets calibrated from RTX 5060 Laptop (8151 MiB CUDA MOSS bf16) 18-batch benchmarks:
# - 540s no prefetch: 304.6s/batch, 131.6s song wait
# - 360s + 1-slot prefetch (batch): 254.2s/batch, 83.4s song wait
# - 180s + 1-slot prefetch (interactive): 272.9s/batch, 36.5s song wait
# - 300s idle unload saved only 0.90s while holding 1733 MiB -> keep conservative 120s default.
_BATCH_CHUNK_SEC = 360.0
_INTERACTIVE_CHUNK_SEC = 180.0
_MIN_WAIT_CHUNK_SEC = 60.0
_WAIT_RTF_SAFETY_MARGIN = 0.65
_AUTO_MIN_TRANSCRIBE_SAMPLES = 2
_AUTO_MIN_TRANSCRIBE_AUDIO_SEC = 180.0
_DEFAULT_FREE_VRAM_FLOOR_MIB = 3584

# Conservative RTF baselines used when no local transcribe samples exist yet.
_BASELINE_RTF_BY_DEVICE: dict[str, float] = {
    "cuda": 6.5,
    "mps": 3.0,
    "cpu": 1.0,
}


@dataclass(slots=True, frozen=True)
class _HardwareBenchmarkRule:
    """Verified local hardware+backend benchmark rule (strictly local backends only)."""

    gpu_tokens: tuple[str, ...]
    min_vram_mib: int
    max_vram_mib: int
    engine_ids: frozenset[str]
    dtypes: frozenset[str]
    measured_rtf: float


_LOCAL_MOSS_HF_ENGINE_IDS: frozenset[str] = frozenset({"moss-hf", "hf"})
_VERIFIED_LOCAL_BENCHMARKS: tuple[_HardwareBenchmarkRule, ...] = (
    _HardwareBenchmarkRule(
        gpu_tokens=("rtx 5060", "laptop"),
        min_vram_mib=7000,
        max_vram_mib=9200,
        engine_ids=_LOCAL_MOSS_HF_ENGINE_IDS,
        dtypes=frozenset({"bfloat16"}),
        measured_rtf=6.5,
    ),
)


def normalize_tuning_mode(raw: str | None) -> str:
    mode = (raw or "auto").strip().lower()
    if mode not in TUNING_MODES:
        raise ValueError(f"Unsupported tuning mode: {raw!r}; choose from {', '.join(TUNING_MODES)}")
    return mode


def normalize_tuning_preference(raw: str | None) -> str:
    pref = (raw or "auto").strip().lower()
    if pref not in TUNING_PREFERENCES:
        raise ValueError(
            f"Unsupported tuning preference: {raw!r}; choose from {', '.join(TUNING_PREFERENCES)}"
        )
    return pref


def _device_family(device: str) -> str:
    lowered = device.strip().lower()
    if lowered.startswith("cuda"):
        return "cuda"
    if lowered == "mps":
        return "mps"
    return "cpu"


def _baseline_chunk_sec(device: str) -> float:
    fam = _device_family(device)
    if fam == "cuda":
        return 540.0
    if fam == "mps":
        return 270.0
    return 180.0


def _match_verified_local_benchmark(
    *,
    runtime: WorkerRuntime,
    gpu_snapshot: dict[str, Any] | None,
    engine_id: str | None,
) -> _HardwareBenchmarkRule | None:
    if not runtime.device.startswith("cuda") or not engine_id or not isinstance(gpu_snapshot, dict):
        return None
    norm_engine = engine_id.strip().lower()
    norm_dtype = runtime.dtype.strip().lower()
    gpu_name = str(gpu_snapshot.get("name") or "").lower()
    total_mib = gpu_snapshot.get("total_mib")
    if not gpu_name or not isinstance(total_mib, int):
        return None
    for rule in _VERIFIED_LOCAL_BENCHMARKS:
        if (
            norm_engine in rule.engine_ids
            and norm_dtype in rule.dtypes
            and rule.min_vram_mib <= total_mib <= rule.max_vram_mib
            and all(tok in gpu_name for tok in rule.gpu_tokens)
        ):
            return rule
    return None


@dataclass(slots=True, frozen=True)
class HardwareFingerprint:
    """Identity key separating local tuning measurements by hardware, engine, model, and dtype."""

    device: str
    gpu_name: str | None
    gpu_total_mib: int | None
    engine_id: str | None
    model_name: str | None
    dtype: str

    def digest(self) -> str:
        payload = {
            "device": self.device,
            "gpu_name": self.gpu_name,
            "gpu_total_mib": self.gpu_total_mib,
            "engine_id": self.engine_id,
            "model_name": self.model_name,
            "dtype": self.dtype,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


@dataclass(slots=True)
class ResolvedTuning:
    """Effective local tuning configuration and provenance (never modified mid-job)."""

    mode: str
    source: str
    preference: str
    strategy: str
    prefetch: bool
    idle_unload_sec: float
    chunk_target_sec: float
    vocal_cache_enabled: bool = True
    vram_limit_mib: int | None = None
    wait_limit_sec: float | None = None
    locked_fields: frozenset[str] = field(default_factory=frozenset)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_telemetry_dict(self) -> dict[str, Any]:
        """Serialize strictly to the Protocol v1 `telemetry.tuning` whitelist."""
        out: dict[str, Any] = {
            "mode": self.mode if self.mode in TUNING_MODES else "auto",
            "source": self.source if self.source in TUNING_SOURCES else "default",
            "preference": self.preference if self.preference in TUNING_PREFERENCES else "auto",
            "strategy": self.strategy if self.strategy in TUNING_STRATEGIES else "baseline",
            "prefetch": bool(self.prefetch),
            "idle_unload_sec": round(float(self.idle_unload_sec), 2),
            "chunk_target_sec": round(float(self.chunk_target_sec), 2),
            "vocal_cache_enabled": bool(self.vocal_cache_enabled),
        }
        if self.vram_limit_mib is not None and self.vram_limit_mib > 0:
            out["vram_limit_mib"] = int(self.vram_limit_mib)
        if self.wait_limit_sec is not None and self.wait_limit_sec > 0:
            out["wait_limit_sec"] = round(float(self.wait_limit_sec), 2)
        return out


class TuningProfileStore:
    """Local atomic JSON store for measured per-hardware/per-job-type worker tuning samples.

    Never modifies user `.env` or `worker.env` files.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_cache_dir() / "tuning_profiles.json"

    def _read_all(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"version": 1, "profiles": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"version": 1, "profiles": {}}
        if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
            return {"version": 1, "profiles": {}}
        return data

    def _write_all(self, data: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, self.path)
        except OSError:
            LOGGER.debug("Failed to persist tuning profile store at %s", self.path, exc_info=True)

    def get_profile(self, fingerprint_key: str) -> dict[str, Any] | None:
        data = self._read_all()
        prof = data["profiles"].get(fingerprint_key)
        return dict(prof) if isinstance(prof, dict) else None

    def save_profile(self, fingerprint_key: str, profile: dict[str, Any]) -> None:
        data = self._read_all()
        data["profiles"][fingerprint_key] = dict(profile)
        if len(data["profiles"]) > 16:
            sorted_keys = sorted(
                data["profiles"].keys(),
                key=lambda k: float(data["profiles"][k].get("updated_at") or 0.0),
                reverse=True,
            )
            data["profiles"] = {k: data["profiles"][k] for k in sorted_keys[:16]}
        self._write_all(data)


def _highest_source(field_sources: dict[str, str], *, used_measured: bool) -> str:
    best = "measured" if used_measured else "default"
    best_rank = _SOURCE_PRIORITY[best]
    for src in field_sources.values():
        rank = _SOURCE_PRIORITY.get(src, 0)
        if rank > best_rank:
            best = src
            best_rank = rank
    return best


def _transcribe_sample_metrics(profile: dict[str, Any] | None) -> tuple[int, float, float | None]:
    """Return ``(samples, total_audio_sec, measured_rtf)`` for transcribe jobs."""
    if not isinstance(profile, dict):
        return 0, 0.0, None
    by_type = profile.get("by_job_type")
    if not isinstance(by_type, dict):
        return 0, 0.0, None
    stats = by_type.get("transcribe")
    if not isinstance(stats, dict):
        return 0, 0.0, None
    samples = int(stats.get("samples") or 0)
    audio_sec = float(stats.get("audio_sec") or 0.0)
    wall_sec = float(stats.get("wall_sec") or 0.0)
    rtf = (audio_sec / wall_sec) if (audio_sec > 0.0 and wall_sec > 0.0) else None
    return samples, audio_sec, rtf


def resolve_tuning(
    *,
    mode: str,
    runtime: WorkerRuntime,
    requested_prefetch: bool,
    requested_idle_unload_sec: float,
    requested_chunk_target_sec: float | None,
    preference: str = "auto",
    prefetch_capable: bool = True,
    vocal_cache_enabled: bool = True,
    vram_limit_mib: int | None = None,
    wait_limit_sec: float | None = None,
    engine_id: str | None = None,
    field_sources: dict[str, str] | None = None,
    gpu_snapshot: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
) -> ResolvedTuning:
    """Resolve effective local tuning parameters conservatively with manual precedence.

    Guarantees:
    - Manual CLI / env / file settings (including explicit prefetch=False) are locked.
    - Never enlarges ``chunk_target_sec`` above the device baseline (540/270/180s) automatically.
    - Never extends idle_unload_sec beyond conservative 120s automatically.
    - Never swaps models or dtypes, and never lets stale ``last_good`` lock out adaptation.
    - Reports actual effective ``prefetch`` and ``vocal_cache_enabled`` capabilities.
    """
    norm_mode = normalize_tuning_mode(mode)
    norm_pref = normalize_tuning_preference(preference)
    sources = dict(field_sources or {})
    explicit_sources = {"cli", "env", "file"}
    locked: set[str] = {key for key, src in sources.items() if src in explicit_sources}

    baseline_chunk = _baseline_chunk_sec(runtime.device)
    chunk_sec = (
        float(requested_chunk_target_sec)
        if requested_chunk_target_sec is not None
        else float(runtime.chunk_target_sec)
    )
    idle_sec = float(requested_idle_unload_sec)
    prefetch = bool(requested_prefetch)
    warnings: list[str] = []

    gpu_total_mib = (
        int(gpu_snapshot["total_mib"])
        if isinstance(gpu_snapshot, dict) and isinstance(gpu_snapshot.get("total_mib"), int)
        else None
    )
    gpu_used_mib = (
        int(gpu_snapshot["used_mib"])
        if isinstance(gpu_snapshot, dict) and isinstance(gpu_snapshot.get("used_mib"), int)
        else None
    )
    gpu_free_mib = (
        max(0, gpu_total_mib - gpu_used_mib)
        if (gpu_total_mib is not None and gpu_used_mib is not None)
        else None
    )

    samples, total_audio_sec, measured_rtf = _transcribe_sample_metrics(profile)
    has_enough_samples = bool(
        samples >= _AUTO_MIN_TRANSCRIBE_SAMPLES
        and total_audio_sec >= _AUTO_MIN_TRANSCRIBE_AUDIO_SEC
        and measured_rtf is not None
    )
    matched_rule = _match_verified_local_benchmark(
        runtime=runtime,
        gpu_snapshot=gpu_snapshot,
        engine_id=engine_id,
    )
    raw_rtf = (
        measured_rtf
        if measured_rtf is not None
        else (
            matched_rule.measured_rtf
            if matched_rule is not None
            else _BASELINE_RTF_BY_DEVICE[_device_family(runtime.device)]
        )
    )
    safe_rtf = max(0.25, raw_rtf * _WAIT_RTF_SAFETY_MARGIN)

    if norm_mode == "fixed":
        if vram_limit_mib is not None:
            if not runtime.device.startswith("cuda"):
                warnings.append("vram_limit_mib has no effect on non-CUDA device")
            elif gpu_total_mib is not None and vram_limit_mib > gpu_total_mib:
                warnings.append(
                    f"vram_limit_mib ({vram_limit_mib}) exceeds GPU total ({gpu_total_mib} MiB)"
                )
        if wait_limit_sec is not None and wait_limit_sec > 0:
            est_chunk_wall = chunk_sec / safe_rtf
            if est_chunk_wall > wait_limit_sec:
                warnings.append(
                    f"fixed chunk_target_sec={chunk_sec:.0f}s may exceed wait_limit_sec={wait_limit_sec:.0f}s "
                    f"(est. {est_chunk_wall:.0f}s/chunk)"
                )
        if prefetch and not prefetch_capable:
            warnings.append(
                "prefetch requested but disabled because worker is --once or lacks a transcription capability"
            )
            prefetch = False
        eff_source = _highest_source(sources, used_measured=False)
        return ResolvedTuning(
            mode="fixed",
            source=eff_source,
            preference=norm_pref,
            strategy="custom",
            prefetch=prefetch,
            idle_unload_sec=idle_sec,
            chunk_target_sec=chunk_sec,
            vocal_cache_enabled=bool(vocal_cache_enabled),
            vram_limit_mib=vram_limit_mib,
            wait_limit_sec=wait_limit_sec,
            locked_fields=frozenset(locked),
            warnings=tuple(warnings),
        )

    degraded = bool(profile.get("degraded")) if isinstance(profile, dict) else False
    degraded_chunk_cap = (
        float(profile["degraded_chunk_cap_sec"])
        if (
            isinstance(profile, dict)
            and isinstance(profile.get("degraded_chunk_cap_sec"), (int, float))
        )
        else None
    )
    last_good = profile.get("last_good") if isinstance(profile, dict) else None

    tight_vram = False
    if vram_limit_mib is not None and not runtime.device.startswith("cuda"):
        warnings.append("vram_limit_mib ignored on non-CUDA device")
    elif runtime.device.startswith("cuda"):
        free_floor = (
            min(4096, vram_limit_mib)
            if vram_limit_mib is not None
            else _DEFAULT_FREE_VRAM_FLOOR_MIB
        )
        if (vram_limit_mib is not None and vram_limit_mib < 6144) or (
            gpu_free_mib is not None and gpu_free_mib < free_floor
        ):
            tight_vram = True

    used_measured = False
    eligible_auto_hw = bool(matched_rule is not None or has_enough_samples)

    if "chunk_target_sec" in locked:
        strategy = "custom"
        if "prefetch" not in locked and norm_pref in {"batch", "interactive"}:
            prefetch = True
    elif norm_pref == "batch":
        chunk_sec = min(baseline_chunk, _BATCH_CHUNK_SEC)
        if "prefetch" not in locked:
            prefetch = True
        strategy = "batch"
    elif norm_pref == "interactive":
        chunk_sec = min(baseline_chunk, _INTERACTIVE_CHUNK_SEC)
        if "prefetch" not in locked:
            prefetch = True
        strategy = "interactive"
    elif eligible_auto_hw:
        # Keep 360s batch chunk target even under tight VRAM so tight VRAM never lengthens 360s -> 540s.
        chunk_sec = min(baseline_chunk, _BATCH_CHUNK_SEC)
        if "prefetch" not in locked:
            prefetch = not tight_vram and not degraded
        strategy = "batch"
        if has_enough_samples:
            used_measured = True
    else:
        chunk_sec = baseline_chunk
        if "prefetch" not in locked:
            prefetch = False
        strategy = "baseline"

    # Apply wait_limit_sec budget downward only (never enlarges chunk_target_sec).
    if wait_limit_sec is not None and wait_limit_sec > 0:
        if has_enough_samples:
            used_measured = True
        max_chunk_for_wait = max(
            _MIN_WAIT_CHUNK_SEC,
            min(baseline_chunk, round(wait_limit_sec * safe_rtf, 1)),
        )
        if "chunk_target_sec" in locked:
            if chunk_sec > max_chunk_for_wait:
                warnings.append(
                    f"locked chunk_target_sec={chunk_sec:.0f}s exceeds wait_limit_sec={wait_limit_sec:.0f}s target ({max_chunk_for_wait:.0f}s)"
                )
        elif max_chunk_for_wait < chunk_sec:
            if max_chunk_for_wait < _INTERACTIVE_CHUNK_SEC:
                chunk_sec = max_chunk_for_wait
                strategy = "interactive"
            elif max_chunk_for_wait < _BATCH_CHUNK_SEC:
                chunk_sec = min(baseline_chunk, _INTERACTIVE_CHUNK_SEC)
                strategy = "interactive"
            else:
                chunk_sec = max_chunk_for_wait

    # Tight VRAM or recent transcribe OOM/VRAM-breach degradation always caps downward only.
    if tight_vram or degraded:
        if "prefetch" not in locked:
            prefetch = False
        if "idle_unload_sec" not in locked:
            idle_sec = min(idle_sec, 60.0)
        if "chunk_target_sec" not in locked and tight_vram and chunk_sec > _BATCH_CHUNK_SEC:
            chunk_sec = min(chunk_sec, _BATCH_CHUNK_SEC)
    if degraded and "chunk_target_sec" not in locked:
        cap = degraded_chunk_cap
        if isinstance(last_good, dict) and isinstance(
            last_good.get("chunk_target_sec"), (int, float)
        ):
            lg_chunk = float(last_good["chunk_target_sec"])
            cap = min(cap, lg_chunk) if cap is not None else lg_chunk
        if cap is not None:
            chunk_sec = min(chunk_sec, max(_MIN_WAIT_CHUNK_SEC, cap))
            used_measured = True

    # Never report prefetch=True when the worker cannot actually prefetch (--once or no ASR capability).
    if not prefetch_capable:
        prefetch = False

    eff_source = _highest_source(sources, used_measured=used_measured)
    return ResolvedTuning(
        mode=norm_mode,
        source=eff_source,
        preference=norm_pref,
        strategy=strategy,
        prefetch=prefetch,
        idle_unload_sec=idle_sec,
        chunk_target_sec=chunk_sec,
        vocal_cache_enabled=bool(vocal_cache_enabled),
        vram_limit_mib=vram_limit_mib,
        wait_limit_sec=wait_limit_sec,
        locked_fields=frozenset(locked),
        warnings=tuple(warnings),
    )


def record_job_outcome(
    store: TuningProfileStore | None,
    fingerprint_key: str | None,
    tuning: ResolvedTuning,
    *,
    job_type: str,
    success: bool,
    oom: bool = False,
    audio_duration_sec: float | None = None,
    wall_sec: float | None = None,
    download_sec: float | None = None,
    peak_vram_mib: int | None = None,
    in_memory_profile: dict[str, Any] | None = None,
) -> tuple[ResolvedTuning, bool]:
    """Update local measured profile and apply conservative degradation between jobs if needed.

    - Only ``job_type == "transcribe"`` clears podcast degradation or updates transcribe ``last_good``.
    - OOM chunk reduction NEVER enlarges an already-short chunk (e.g. 60s stays 60s).
    - When ``fingerprint_key`` is None, degradation state is still tracked in ``in_memory_profile``
      so boundary re-evaluation preserves OOM rollback without writing an unknown-card disk profile.
    """
    vram_exceeded = bool(
        tuning.vram_limit_mib is not None
        and peak_vram_mib is not None
        and peak_vram_mib > tuning.vram_limit_mib
    )
    need_degrade = bool(oom or vram_exceeded)
    is_transcribe = job_type == "transcribe"

    if store is not None and fingerprint_key:
        profile: dict[str, Any] = store.get_profile(fingerprint_key) or {"by_job_type": {}}
    elif in_memory_profile is not None:
        profile = in_memory_profile
        profile.setdefault("by_job_type", {})
    else:
        profile = {"by_job_type": {}}

    by_type = profile.setdefault("by_job_type", {})
    jt_stats = by_type.setdefault(
        job_type,
        {
            "samples": 0,
            "audio_sec": 0.0,
            "wall_sec": 0.0,
            "download_sec": 0.0,
            "peak_vram_mib": 0,
            "oom_count": 0,
        },
    )

    if success and not need_degrade:
        jt_stats["samples"] = int(jt_stats.get("samples") or 0) + 1
        if audio_duration_sec is not None and audio_duration_sec > 0:
            jt_stats["audio_sec"] = round(
                float(jt_stats.get("audio_sec") or 0.0) + audio_duration_sec, 2
            )
        if wall_sec is not None and wall_sec > 0:
            jt_stats["wall_sec"] = round(float(jt_stats.get("wall_sec") or 0.0) + wall_sec, 2)
        if download_sec is not None and download_sec >= 0:
            jt_stats["download_sec"] = round(
                float(jt_stats.get("download_sec") or 0.0) + download_sec, 2
            )
        if peak_vram_mib is not None and peak_vram_mib > 0:
            jt_stats["peak_vram_mib"] = max(
                int(jt_stats.get("peak_vram_mib") or 0), int(peak_vram_mib)
            )
        if is_transcribe:
            profile["degraded"] = False
            profile.pop("degraded_chunk_cap_sec", None)
            profile["last_good"] = {
                "prefetch": tuning.prefetch,
                "idle_unload_sec": tuning.idle_unload_sec,
                "chunk_target_sec": tuning.chunk_target_sec,
            }
        profile["updated_at"] = round(time.time(), 2)
        if store is not None and fingerprint_key:
            store.save_profile(fingerprint_key, profile)
        return tuning, False

    if need_degrade:
        if oom:
            jt_stats["oom_count"] = int(jt_stats.get("oom_count") or 0) + 1
        if peak_vram_mib is not None and peak_vram_mib > 0:
            jt_stats["peak_vram_mib"] = max(
                int(jt_stats.get("peak_vram_mib") or 0), int(peak_vram_mib)
            )
        if is_transcribe:
            profile["degraded"] = True

        if tuning.mode == "fixed":
            profile["updated_at"] = round(time.time(), 2)
            if store is not None and fingerprint_key:
                store.save_profile(fingerprint_key, profile)
            return tuning, True

        last_good = profile.get("last_good") if isinstance(profile.get("last_good"), dict) else None
        new_prefetch = tuning.prefetch if "prefetch" in tuning.locked_fields else False
        new_idle = (
            tuning.idle_unload_sec
            if "idle_unload_sec" in tuning.locked_fields
            else min(tuning.idle_unload_sec, 60.0)
        )
        new_chunk = tuning.chunk_target_sec
        if is_transcribe and "chunk_target_sec" not in tuning.locked_fields:
            if last_good and isinstance(last_good.get("chunk_target_sec"), (int, float)):
                new_chunk = min(new_chunk, float(last_good["chunk_target_sec"]))
            if oom:
                # Never enlarge an already-short chunk on OOM (e.g. 60s stays 60s).
                shrunk = max(_MIN_WAIT_CHUNK_SEC, round(new_chunk * 0.75, 1))
                new_chunk = min(new_chunk, shrunk)
            prev_cap = profile.get("degraded_chunk_cap_sec")
            if isinstance(prev_cap, (int, float)):
                new_chunk = min(new_chunk, float(prev_cap))
            profile["degraded_chunk_cap_sec"] = new_chunk
        profile["updated_at"] = round(time.time(), 2)
        if store is not None and fingerprint_key:
            store.save_profile(fingerprint_key, profile)

        updated = ResolvedTuning(
            mode=tuning.mode,
            source=tuning.source,
            preference=tuning.preference,
            strategy=tuning.strategy,
            prefetch=new_prefetch,
            idle_unload_sec=new_idle,
            chunk_target_sec=new_chunk,
            vocal_cache_enabled=tuning.vocal_cache_enabled,
            vram_limit_mib=tuning.vram_limit_mib,
            wait_limit_sec=tuning.wait_limit_sec,
            locked_fields=tuning.locked_fields,
            warnings=tuning.warnings,
        )
        return updated, True

    return tuning, False


def build_worker_telemetry(
    *,
    device: str,
    models_loaded: bool,
    active_job_id: str | None,
    tuning: ResolvedTuning | None,
    version: str = __version__,
    gpu_override: dict[str, Any] | None = None,
    sample_gpu: bool = True,
) -> dict[str, Any]:
    """Build strictly whitelisted Protocol v1 top-level `telemetry` payload.

    Never includes logs, URLs, credentials, file paths, lyrics, env vars, or job history.
    """
    gpu_data: dict[str, Any] | None
    if gpu_override is not None:
        gpu_data = _filter_gpu_whitelist(gpu_override)
    elif sample_gpu:
        gpu_data = sample_gpu_telemetry(device)
    else:
        gpu_data = None

    payload: dict[str, Any] = {
        "models_loaded": bool(models_loaded),
        "active_job_id": str(active_job_id) if active_job_id else None,
        "version": str(version),
    }
    if gpu_data is not None:
        payload["gpu"] = gpu_data
    if tuning is not None:
        payload["tuning"] = tuning.to_telemetry_dict()
    return payload


_GPU_NUMERIC_KEYS: tuple[str, ...] = (
    "utilization_pct",
    "used_mib",
    "total_mib",
    "temperature_c",
    "allocated_mib",
    "reserved_mib",
    "peak_mib",
)


def _filter_gpu_whitelist(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    name = raw.get("name")
    if isinstance(name, str) and name.strip():
        out["name"] = name.strip()[:128]
    for key in _GPU_NUMERIC_KEYS:
        val = raw.get(key)
        if isinstance(val, bool) or val is None:
            continue
        if isinstance(val, (int, float)):
            out[key] = int(round(float(val)))
    return out or None
