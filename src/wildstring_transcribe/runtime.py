"""Cross-platform compute device, cache, and ffmpeg runtime resolution."""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

_DTYPE_ALIASES = {
    "auto": "auto",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "fp32": "float32",
    "float32": "float32",
}


@dataclass(slots=True, frozen=True)
class WorkerRuntime:
    """Resolved execution parameters for transcription and voiceprint extraction."""

    device: str
    dtype: str
    chunk_target_sec: float
    voiceprint_device: str


def _get_torch(torch_module: Any = None) -> Any | None:
    if torch_module is not None:
        return torch_module
    try:
        import torch

        return torch
    except ImportError:
        return None


def _has_cuda(torch_mod: Any | None) -> bool:
    return bool(torch_mod is not None and torch_mod.cuda.is_available())


def _has_mps(torch_mod: Any | None) -> bool:
    return bool(
        torch_mod is not None
        and hasattr(torch_mod.backends, "mps")
        and torch_mod.backends.mps.is_available()
    )


def normalize_dtype_name(dtype: str) -> str:
    """Normalize shorthand dtype names such as bf16/fp16/fp32."""
    key = dtype.strip().lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return _DTYPE_ALIASES[key]


def resolve_runtime(
    device: str = "auto",
    dtype: str = "auto",
    chunk_target_sec: float | None = None,
    voiceprint_device: str = "auto",
    *,
    torch_module: Any = None,
) -> WorkerRuntime:
    """Resolve device, precision, chunk duration, and voiceprint device safely."""
    torch_mod = _get_torch(torch_module)
    has_cuda = _has_cuda(torch_mod)
    has_mps = _has_mps(torch_mod)
    norm_dtype = normalize_dtype_name(dtype)

    req_device = device.strip().lower()
    if req_device == "auto":
        if has_cuda:
            resolved_device = "cuda:0"
        elif has_mps:
            resolved_device = "mps"
        else:
            resolved_device = "cpu"
    elif req_device == "cuda" or req_device.startswith("cuda:"):
        if has_cuda:
            resolved_device = "cuda:0" if req_device == "cuda" else req_device
        else:
            LOGGER.warning("CUDA requested (%s) but unavailable; falling back to cpu", device)
            resolved_device = "cpu"
    elif req_device == "mps":
        if has_mps:
            resolved_device = "mps"
        else:
            LOGGER.warning("MPS requested but unavailable; falling back to cpu")
            resolved_device = "cpu"
    elif req_device == "cpu":
        resolved_device = "cpu"
    else:
        raise ValueError(f"Unsupported device: {device!r}")

    if resolved_device == "cpu":
        resolved_dtype = "float32"
    elif norm_dtype == "auto":
        if resolved_device.startswith("cuda"):
            bf16_ok = bool(torch_mod is not None and torch_mod.cuda.is_bf16_supported())
            resolved_dtype = "bfloat16" if bf16_ok else "float16"
        else:
            resolved_dtype = "float16"
    else:
        resolved_dtype = norm_dtype

    if chunk_target_sec is not None:
        resolved_chunk_sec = float(chunk_target_sec)
        if resolved_chunk_sec <= 0:
            raise ValueError(f"chunk_target_sec must be positive, got {chunk_target_sec}")
    elif resolved_device.startswith("cuda"):
        resolved_chunk_sec = 540.0
    elif resolved_device == "mps":
        resolved_chunk_sec = 270.0
    else:
        resolved_chunk_sec = 180.0

    req_vp = voiceprint_device.strip().lower()
    if req_vp == "auto":
        resolved_vp_device = "cuda" if (resolved_device.startswith("cuda") and has_cuda) else "cpu"
    elif req_vp == "cuda" or req_vp.startswith("cuda:"):
        resolved_vp_device = req_vp if has_cuda else "cpu"
    elif req_vp == "mps":
        resolved_vp_device = "mps" if has_mps else "cpu"
    elif req_vp == "cpu":
        resolved_vp_device = "cpu"
    else:
        raise ValueError(f"Unsupported voiceprint_device: {voiceprint_device!r}")

    return WorkerRuntime(
        device=resolved_device,
        dtype=resolved_dtype,
        chunk_target_sec=resolved_chunk_sec,
        voiceprint_device=resolved_vp_device,
    )


def torch_dtype_from_name(name: str, *, torch_module: Any = None) -> Any:
    """Convert canonical dtype name to ``torch.dtype``."""
    torch_mod = _get_torch(torch_module)
    if torch_mod is None:
        raise ImportError("PyTorch is required to resolve torch.dtype")
    norm = normalize_dtype_name(name)
    mapping = {
        "bfloat16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "float32": torch_mod.float32,
    }
    if norm not in mapping:
        raise ValueError(f"Cannot map dtype {name!r} to concrete torch.dtype")
    return mapping[norm]


def clear_device_cache(device_str: str, *, torch_module: Any = None) -> None:
    """Release cached device memory between chunks or on idle unload."""
    torch_mod = _get_torch(torch_module)
    if torch_mod is None:
        return
    if device_str.startswith("cuda") and _has_cuda(torch_mod):
        torch_mod.cuda.empty_cache()
    elif device_str == "mps" and hasattr(torch_mod, "mps"):
        if hasattr(torch_mod.mps, "empty_cache"):
            torch_mod.mps.empty_cache()


def reset_peak_vram(device_str: str, *, torch_module: Any = None) -> None:
    """Reset CUDA peak memory tracker if running on CUDA."""
    torch_mod = _get_torch(torch_module)
    if torch_mod is None:
        return
    if device_str.startswith("cuda") and _has_cuda(torch_mod):
        torch_mod.cuda.reset_peak_memory_stats(device_str)


def get_peak_vram_mib(device_str: str, *, torch_module: Any = None) -> int | None:
    """Read peak allocated CUDA memory in MiB, or None for non-CUDA backends."""
    torch_mod = _get_torch(torch_module)
    if torch_mod is None:
        return None
    if device_str.startswith("cuda") and _has_cuda(torch_mod):
        peak_bytes = int(torch_mod.cuda.max_memory_allocated(device_str))
        return int(round(peak_bytes / (1024 * 1024)))
    return None


def default_cache_dir() -> Path:
    """Return local model cache root, respecting WILDSTRING_TRANSCRIBE_CACHE_DIR."""
    override = os.environ.get("WILDSTRING_TRANSCRIBE_CACHE_DIR")
    if override and override.strip():
        return Path(override).expanduser()
    return Path.home() / ".cache" / "wildstring-transcribe"


def default_config_dir() -> Path:
    """Return user config root for worker.env, respecting XDG_CONFIG_HOME / APPDATA."""
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        if appdata and appdata.strip():
            return Path(appdata).expanduser() / "wildstring-transcribe"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg and xdg.strip():
        return Path(xdg).expanduser() / "wildstring-transcribe"
    return Path.home() / ".config" / "wildstring-transcribe"


def resolve_model_source(
    explicit: str | None,
    *,
    env_var: str,
    cache_subdir: str,
    default_repo_id: str,
) -> str:
    """Resolve model path or Hugging Face repo ID from CLI flag, env var, or local cache."""
    if explicit and explicit.strip():
        expanded = Path(explicit).expanduser()
        return str(expanded) if expanded.exists() else explicit.strip()

    env_val = os.environ.get(env_var)
    if env_val and env_val.strip():
        expanded = Path(env_val.strip()).expanduser()
        return str(expanded) if expanded.exists() else env_val.strip()

    cached = default_cache_dir() / cache_subdir
    if cached.is_dir() and any(cached.iterdir()):
        return str(cached)

    return default_repo_id


def detect_ffmpeg() -> tuple[str | None, str | None]:
    """Locate ffmpeg and ffprobe executables on PATH."""
    return shutil.which("ffmpeg"), shutil.which("ffprobe")
