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
TUNING_SOURCES: tuple[str, ...] = ("default", "file", "env", "cli", "measured")
_SOURCE_PRIORITY: dict[str, int] = {
    "default": 0,
    "measured": 1,
    "file": 2,
    "env": 3,
    "cli": 4,
}

# Conservative RTF baselines used only to bound chunk duration downward when wait_limit_sec is set.
_BASELINE_RTF_BY_DEVICE: dict[str, float] = {
    "cuda": 8.0,
    "mps": 3.0,
    "cpu": 1.0,
}


def normalize_tuning_mode(raw: str | None) -> str:
    mode = (raw or "auto").strip().lower()
    if mode not in TUNING_MODES:
        raise ValueError(f"Unsupported tuning mode: {raw!r}; choose from {', '.join(TUNING_MODES)}")
    return mode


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
    prefetch: bool
    idle_unload_sec: float
    chunk_target_sec: float
    vram_limit_mib: int | None = None
    wait_limit_sec: float | None = None
    locked_fields: frozenset[str] = field(default_factory=frozenset)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_telemetry_dict(self) -> dict[str, Any]:
        """Serialize strictly to the Protocol v2 `telemetry.tuning` whitelist."""
        out: dict[str, Any] = {
            "mode": self.mode if self.mode in TUNING_MODES else "auto",
            "source": self.source if self.source in TUNING_SOURCES else "default",
            "prefetch": bool(self.prefetch),
            "idle_unload_sec": round(float(self.idle_unload_sec), 2),
            "chunk_target_sec": round(float(self.chunk_target_sec), 2),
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
        # Keep profile store bounded to the 16 most recently updated hardware fingerprints.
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


def _estimate_measured_rtf(
    profile: dict[str, Any] | None, job_type: str = "transcribe"
) -> float | None:
    if not profile:
        return None
    by_type = profile.get("by_job_type")
    if not isinstance(by_type, dict):
        return None
    stats = by_type.get(job_type)
    if not isinstance(stats, dict):
        return None
    audio_sec = float(stats.get("audio_sec") or 0.0)
    wall_sec = float(stats.get("wall_sec") or 0.0)
    if audio_sec > 0.0 and wall_sec > 0.0:
        return audio_sec / wall_sec
    return None


def resolve_tuning(
    *,
    mode: str,
    runtime: WorkerRuntime,
    requested_prefetch: bool,
    requested_idle_unload_sec: float,
    requested_chunk_target_sec: float | None,
    vram_limit_mib: int | None = None,
    wait_limit_sec: float | None = None,
    field_sources: dict[str, str] | None = None,
    gpu_snapshot: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
) -> ResolvedTuning:
    """Resolve effective local tuning parameters conservatively with manual precedence.

    Guarantees:
    - Manual CLI / env / file settings are locked and never overwritten by auto/measured tuning.
    - Never enlarges ``chunk_target_sec`` above the device baseline (540/270/180s) automatically.
    - Never swaps models or dtypes.
    """
    norm_mode = normalize_tuning_mode(mode)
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

    if norm_mode == "fixed":
        if vram_limit_mib is not None:
            if not runtime.device.startswith("cuda"):
                warnings.append("vram_limit_mib has no effect on non-CUDA device")
            elif gpu_total_mib is not None and vram_limit_mib > gpu_total_mib:
                warnings.append(
                    f"vram_limit_mib ({vram_limit_mib}) exceeds GPU total ({gpu_total_mib} MiB)"
                )
        if wait_limit_sec is not None and wait_limit_sec > 0:
            est_rtf = (
                _estimate_measured_rtf(profile)
                or _BASELINE_RTF_BY_DEVICE[_device_family(runtime.device)]
            )
            est_chunk_wall = chunk_sec / max(0.25, est_rtf)
            if est_chunk_wall > wait_limit_sec:
                warnings.append(
                    f"fixed chunk_target_sec={chunk_sec:.0f}s may exceed wait_limit_sec={wait_limit_sec:.0f}s "
                    f"(est. {est_chunk_wall:.0f}s/chunk)"
                )
        eff_source = _highest_source(sources, used_measured=False)
        return ResolvedTuning(
            mode="fixed",
            source=eff_source,
            prefetch=prefetch,
            idle_unload_sec=idle_sec,
            chunk_target_sec=chunk_sec,
            vram_limit_mib=vram_limit_mib,
            wait_limit_sec=wait_limit_sec,
            locked_fields=frozenset(locked),
            warnings=tuple(warnings),
        )

    used_measured = False
    last_good = profile.get("last_good") if isinstance(profile, dict) else None
    degraded = bool(profile.get("degraded")) if isinstance(profile, dict) else False

    if isinstance(last_good, dict):
        if "idle_unload_sec" not in locked and isinstance(
            last_good.get("idle_unload_sec"), (int, float)
        ):
            idle_sec = max(30.0, min(600.0, float(last_good["idle_unload_sec"])))
            used_measured = True
        if "prefetch" not in locked and isinstance(last_good.get("prefetch"), bool):
            prefetch = bool(last_good["prefetch"])
            used_measured = True
        if "chunk_target_sec" not in locked and isinstance(
            last_good.get("chunk_target_sec"), (int, float)
        ):
            # Never enlarge chunk_target_sec automatically beyond the device baseline.
            chunk_sec = max(60.0, min(baseline_chunk, float(last_good["chunk_target_sec"])))
            used_measured = True
    elif runtime.device.startswith("cuda") and not degraded:
        # Conservative initial heuristics when no measured samples exist yet.
        if (
            "idle_unload_sec" not in locked
            and gpu_total_mib is not None
            and gpu_total_mib >= 12000
            and (gpu_free_mib is None or gpu_free_mib >= 4096)
        ):
            idle_sec = max(idle_sec, 300.0)

    # Bounded mode constraints (also respected if limits were explicitly set in auto mode).
    effective_vram_limit = vram_limit_mib
    if norm_mode == "bounded" or effective_vram_limit is not None:
        if effective_vram_limit is not None:
            if not runtime.device.startswith("cuda"):
                warnings.append("vram_limit_mib ignored on non-CUDA device")
            else:
                tight_vram = effective_vram_limit < 6144 or (
                    gpu_free_mib is not None and gpu_free_mib < min(4096, effective_vram_limit)
                )
                if tight_vram:
                    if "prefetch" not in locked:
                        prefetch = False
                    if "idle_unload_sec" not in locked:
                        idle_sec = min(idle_sec, 60.0)

    if (
        (norm_mode == "bounded" or wait_limit_sec is not None)
        and wait_limit_sec is not None
        and wait_limit_sec > 0
    ):
        est_rtf = (
            _estimate_measured_rtf(profile)
            or _BASELINE_RTF_BY_DEVICE[_device_family(runtime.device)]
        )
        bounded_chunk = max(60.0, min(baseline_chunk, round(wait_limit_sec * est_rtf, 1)))
        if "chunk_target_sec" not in locked and bounded_chunk < chunk_sec:
            chunk_sec = bounded_chunk
        elif "chunk_target_sec" in locked and chunk_sec > bounded_chunk:
            warnings.append(
                f"locked chunk_target_sec={chunk_sec:.0f}s exceeds wait_limit_sec={wait_limit_sec:.0f}s target ({bounded_chunk:.0f}s)"
            )

    if degraded:
        if "prefetch" not in locked:
            prefetch = False
        if "idle_unload_sec" not in locked:
            idle_sec = min(idle_sec, 60.0)

    eff_source = _highest_source(sources, used_measured=used_measured)
    return ResolvedTuning(
        mode=norm_mode,
        source=eff_source,
        prefetch=prefetch,
        idle_unload_sec=idle_sec,
        chunk_target_sec=chunk_sec,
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
) -> tuple[ResolvedTuning, bool]:
    """Update local measured profile and apply conservative degradation between jobs if needed.

    Returns ``(updated_tuning, degraded_now)``. Never modifies user `.env` files.
    """
    vram_exceeded = bool(
        tuning.vram_limit_mib is not None
        and peak_vram_mib is not None
        and peak_vram_mib > tuning.vram_limit_mib
    )
    need_degrade = bool(oom or vram_exceeded)

    profile: dict[str, Any] = (
        store.get_profile(fingerprint_key) if (store is not None and fingerprint_key) else None
    ) or {"by_job_type": {}}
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
        profile["degraded"] = False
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
        profile["degraded"] = True
        profile["updated_at"] = round(time.time(), 2)
        if store is not None and fingerprint_key:
            store.save_profile(fingerprint_key, profile)

        if tuning.mode == "fixed":
            return tuning, True

        last_good = profile.get("last_good") if isinstance(profile.get("last_good"), dict) else None
        new_prefetch = tuning.prefetch if "prefetch" in tuning.locked_fields else False
        new_idle = (
            tuning.idle_unload_sec
            if "idle_unload_sec" in tuning.locked_fields
            else min(tuning.idle_unload_sec, 60.0)
        )
        new_chunk = tuning.chunk_target_sec
        if "chunk_target_sec" not in tuning.locked_fields:
            if last_good and isinstance(last_good.get("chunk_target_sec"), (int, float)):
                new_chunk = min(tuning.chunk_target_sec, float(last_good["chunk_target_sec"]))
            if oom:
                new_chunk = max(120.0, round(new_chunk * 0.75, 1))
        updated = ResolvedTuning(
            mode=tuning.mode,
            source=tuning.source,
            prefetch=new_prefetch,
            idle_unload_sec=new_idle,
            chunk_target_sec=new_chunk,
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
    """Build strictly whitelisted Protocol v2 top-level `telemetry` payload.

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
