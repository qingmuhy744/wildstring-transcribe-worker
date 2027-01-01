"""Command-line entrypoint for local transcription and WildString worker daemon."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import platform
import re
import shutil
import socket
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from wildstring_transcribe import (
    DEFAULT_CAMPPLUS_MODEL_FILE,
    DEFAULT_ECAPA_SOURCE,
    DEFAULT_TRANSCRIPTION_MODEL,
    DEFAULT_VOICEPRINT_BACKEND,
    DEFAULT_WESPEAKER_LM_MODEL_FILE,
    PROTOCOL_VERSION,
    __version__,
)
from wildstring_transcribe.ebook_translate import DEFAULT_TRANSLATION_MODEL, HyMt3TranslatorBackend
from wildstring_transcribe.ebook_tts import (
    DEFAULT_SUBPROCESS_TIMEOUT_SEC,
    DEFAULT_TTS_MODEL,
    Zonos3Backend,
)
from wildstring_transcribe.engines.base import ChunkTranscriber, TranscriptionEngine
from wildstring_transcribe.engines.registry import create_engine, list_engines
from wildstring_transcribe.exporters import export_segments_json, export_srt, export_txt
from wildstring_transcribe.lyrics_align import (
    DEFAULT_LYRICS_ALIGNER,
    DEFAULT_VOCAL_SEPARATOR,
    DEFAULT_W2V_ZH_MODEL,
    create_lyrics_aligner,
    create_vocal_separator,
    export_enhanced_lrc,
    export_lrc,
    run_lyrics_alignment_pipeline,
)
from wildstring_transcribe.pipeline import run_transcription_pipeline
from wildstring_transcribe.runtime import (
    WorkerRuntime,
    default_cache_dir,
    default_config_dir,
    detect_ffmpeg,
    resolve_model_source,
    resolve_runtime,
)
from wildstring_transcribe.schemas import TextEmbedItem, ebook_model_id, validate_player_segments
from wildstring_transcribe.text_embed import TextEmbedder
from wildstring_transcribe.voiceprint import (
    VoiceprintBackend,
    create_voiceprint_extractor,
    list_voiceprint_backends,
    resolve_onnx_voiceprint_path,
)
from wildstring_transcribe.worker import (
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_JOB_TYPES,
    SUPPORTED_JOB_TYPES,
    WildStringWorkerClient,
    WorkerAuthError,
    WorkerConfig,
    WorkerProtocolUpgradeError,
    run_worker_loop,
)

LOGGER = logging.getLogger(__name__)
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DOUBLE_QUOTE_ESCAPES = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    '"': '"',
    "\\": "\\",
}


def _unescape_double_quoted(raw: str) -> str:
    out: list[str] = []
    i = 0
    length = len(raw)
    while i < length:
        ch = raw[i]
        if ch == "\\" and i + 1 < length and raw[i + 1] in _DOUBLE_QUOTE_ESCAPES:
            out.append(_DOUBLE_QUOTE_ESCAPES[raw[i + 1]])
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a .env file without external dependencies."""
    parsed: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_RE.match(key):
            continue
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            val = _unescape_double_quoted(val[1:-1])
        elif len(val) >= 2 and val[0] == "'" and val[-1] == "'":
            val = val[1:-1]
        else:
            comment_match = re.search(r"\s+#", val)
            if comment_match is not None:
                val = val[: comment_match.start()].rstrip()
        parsed[key] = val
    return parsed


def _extract_env_file_flags(argv: Sequence[str]) -> tuple[Path | None, bool]:
    """Pre-scan CLI argv for --env-file / --no-env-file before parser defaults bind os.environ."""
    env_file: Path | None = None
    no_env_file = False
    i = 0
    total = len(argv)
    while i < total:
        token = argv[i]
        if token == "--":
            break
        if token == "--no-env-file":
            no_env_file = True
        elif token == "--env-file":
            if i + 1 < total:
                env_file = Path(argv[i + 1])
                i += 1
        elif token.startswith("--env-file="):
            env_file = Path(token.split("=", 1)[1])
        i += 1
    return env_file, no_env_file


def load_env_file(
    explicit_path: Path | None = None,
    *,
    no_env_file: bool = False,
    cwd: Path | None = None,
) -> tuple[Path | None, dict[str, str]]:
    """Load environment defaults from .env without overriding existing os.environ keys."""
    if no_env_file:
        return None, {}

    target: Path | None = None
    if explicit_path is not None:
        candidate = explicit_path.expanduser()
        if not candidate.is_file():
            raise SystemExit(f"Env file not found: {candidate}")
        target = candidate
    else:
        base_dir = cwd if cwd is not None else Path.cwd()
        for candidate in (base_dir / ".env", default_config_dir() / "worker.env"):
            if candidate.is_file():
                target = candidate
                break

    if target is None:
        return None, {}

    values = parse_dotenv(target.read_text(encoding="utf-8"))
    applied: dict[str, str] = {}
    for key, value in values.items():
        if key not in os.environ:
            os.environ[key] = value
            applied[key] = value
    return target, applied


def _env_str(name: str, default: str | None = None) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return default
    cleaned = raw.strip()
    return cleaned if cleaned else default


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise SystemExit(f"Invalid integer for environment variable {name}: {raw!r}") from exc


def _env_optional_int(name: str, default: int | None = None) -> int | None:
    raw = _env_str(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise SystemExit(f"Invalid integer for environment variable {name}: {raw!r}") from exc


def _env_float(name: str, default: float | None) -> float | None:
    raw = _env_str(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise SystemExit(f"Invalid float for environment variable {name}: {raw!r}") from exc


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env_str(name)
    if raw is None:
        return default
    lowered = raw.lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise SystemExit(f"Invalid boolean for environment variable {name}: {raw!r}")


def _add_env_options(parser: argparse.ArgumentParser, *, suppress_default: bool = False) -> None:
    default_path: Any = argparse.SUPPRESS if suppress_default else None
    default_flag: Any = argparse.SUPPRESS if suppress_default else False
    parser.add_argument(
        "--env-file",
        type=Path,
        default=default_path,
        help="Path to .env file (default: ./.env or ~/.config/wildstring-transcribe/worker.env).",
    )
    parser.add_argument(
        "--no-env-file",
        action="store_true",
        default=default_flag,
        help="Disable automatic loading of .env / worker.env.",
    )


def _split_hotwords(values: list[str] | None, hotwords_file: Path | None) -> list[str]:
    words: list[str] = []
    for item in values or []:
        for part in re.split(r"[,，、\n]+", item):
            cleaned = part.strip()
            if cleaned:
                words.append(cleaned)
    if hotwords_file is not None:
        raw = hotwords_file.read_text(encoding="utf-8").strip()
        if raw.startswith("["):
            loaded = json.loads(raw)
            if isinstance(loaded, list):
                for entry in loaded:
                    cleaned = str(entry).strip()
                    if cleaned:
                        words.append(cleaned)
        else:
            for line in raw.splitlines():
                cleaned = line.strip()
                if cleaned and not cleaned.startswith("#"):
                    words.append(cleaned)
    return words


def _parse_formats(raw: str) -> list[str]:
    valid = {"json", "srt", "txt"}
    chosen: list[str] = []
    for part in raw.split(","):
        fmt = part.strip().lower()
        if not fmt:
            continue
        if fmt not in valid:
            raise SystemExit(f"Unsupported export format {fmt!r}; choose from json, srt, txt")
        if fmt not in chosen:
            chosen.append(fmt)
    return chosen or ["json"]


def _parse_job_types(raw: str | None, *, no_voiceprint: bool) -> tuple[str, ...]:
    if not raw or raw.strip().lower() == "auto":
        return tuple(
            jt for jt in DEFAULT_JOB_TYPES if not (no_voiceprint and jt == "voiceprint_only")
        )
    chosen: list[str] = []
    for part in raw.split(","):
        jt = part.strip().lower()
        if not jt:
            continue
        if jt not in SUPPORTED_JOB_TYPES:
            raise SystemExit(
                f"Unsupported job type {jt!r}; choose from {', '.join(SUPPORTED_JOB_TYPES)}"
            )
        if jt not in chosen:
            chosen.append(jt)
    if not chosen:
        raise SystemExit("At least one job type must be specified")
    if no_voiceprint and chosen == ["voiceprint_only"]:
        raise SystemExit("--job-types voiceprint_only cannot be combined with --no-voiceprint")
    return tuple(chosen)


def _add_backend_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--engine",
        default=_env_str("WILDSTRING_ENGINE"),
        help="Transcription engine ID (e.g. moss-hf, moss-vllm). Overrides --backend.",
    )
    parser.add_argument(
        "--backend",
        choices=["hf", "vllm"],
        default=None,
        help="Legacy alias for --engine (hf -> moss-hf, vllm -> moss-vllm).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="ASR/diarization model directory or Hugging Face repo ID.",
    )
    parser.add_argument(
        "--revision",
        default=_env_str("WILDSTRING_TRANSCRIBE_REVISION"),
        help="Optional HF model revision/commit.",
    )
    parser.add_argument(
        "--vllm-base-url",
        default=_env_str("WILDSTRING_VLLM_BASE_URL"),
        help="OpenAI-compatible vLLM base URL.",
    )
    parser.add_argument(
        "--vllm-model",
        default=_env_str("WILDSTRING_VLLM_MODEL"),
        help="Served vLLM model name.",
    )
    parser.add_argument(
        "--vllm-api-key",
        default=_env_str("WILDSTRING_VLLM_API_KEY", "EMPTY"),
        help="vLLM bearer API key.",
    )
    parser.add_argument(
        "--vllm-timeout",
        type=float,
        default=_env_float("WILDSTRING_VLLM_TIMEOUT", 600.0),
    )
    parser.add_argument(
        "--voiceprint-backend",
        default=_env_str("WILDSTRING_VOICEPRINT_BACKEND", DEFAULT_VOICEPRINT_BACKEND),
        choices=[
            "campplus-onnx",
            "campplus",
            "wespeaker-resnet34-lm-onnx",
            "wespeaker-lm",
            "ecapa-speechbrain",
            "ecapa",
        ],
        help="Speaker embedding backend ID (default: campplus-onnx).",
    )
    parser.add_argument(
        "--voiceprint-model",
        default=None,
        help="Speaker embedding model file/directory or Hugging Face repo ID.",
    )
    parser.add_argument(
        "--ecapa-model",
        default=None,
        help="Legacy alias for --voiceprint-model.",
    )
    parser.add_argument(
        "--voiceprint-threads",
        type=int,
        default=_env_int("WILDSTRING_VOICEPRINT_THREADS", 2),
        help="CPU threads for ONNX voiceprint inference (default: 2).",
    )
    parser.add_argument(
        "--device",
        default=_env_str("WILDSTRING_DEVICE", "auto"),
        help="Compute device: auto, cuda, mps, cpu.",
    )
    parser.add_argument(
        "--dtype",
        default=_env_str("WILDSTRING_DTYPE", "auto"),
        help="Model precision: auto, bf16, fp16, fp32.",
    )
    parser.add_argument(
        "--voiceprint-device",
        default=_env_str("WILDSTRING_VOICEPRINT_DEVICE", "auto"),
        help="Voiceprint device: auto, cuda, mps, cpu.",
    )
    parser.add_argument(
        "--chunk-sec",
        type=float,
        default=_env_float("WILDSTRING_CHUNK_SEC", None),
        help="Target chunk seconds.",
    )
    parser.add_argument(
        "--overlap-sec",
        type=float,
        default=_env_float("WILDSTRING_OVERLAP_SEC", 15.0),
        help="Chunk overlap seconds.",
    )
    parser.add_argument(
        "--no-voiceprint",
        action="store_true",
        default=_env_bool("WILDSTRING_NO_VOICEPRINT", False),
        help="Skip speaker embeddings and cue seed extraction.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wildstring-transcribe",
        description="WildString cross-platform podcast transcription & speaker voiceprint worker.",
    )
    log_level_default = (_env_str("WILDSTRING_LOG_LEVEL", "INFO") or "INFO").upper()
    parser.add_argument(
        "--log-level",
        default=log_level_default,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    _add_env_options(parser, suppress_default=False)
    sub = parser.add_subparsers(dest="command", required=True)

    local_p = sub.add_parser("local", help="Transcribe a local audio file to segments.json.")
    _add_env_options(local_p, suppress_default=True)
    local_p.add_argument("audio", type=Path, help="Input audio file path.")
    local_p.add_argument("--out-dir", type=Path, default=None, help="Output directory.")
    local_p.add_argument(
        "--formats",
        default="json",
        help="Comma-separated output formats from {json,srt,txt} (default: json).",
    )
    local_p.add_argument(
        "--hotwords",
        action="append",
        default=None,
        help="Comma-separated hotwords (repeatable).",
    )
    local_p.add_argument("--hotwords-file", type=Path, default=None, help="Path to hotwords list.")
    local_p.add_argument("--prompt", default=None, help="Custom base transcription prompt.")
    local_p.add_argument(
        "--no-local-naming",
        action="store_true",
        help="Keep raw [Sxx] labels instead of resolving cue names locally.",
    )
    local_p.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep normalized WAV and sliced chunk directory.",
    )
    _add_backend_options(local_p)

    worker_p = sub.add_parser("worker", help="Run stateless HTTP pull worker against WildString.")
    _add_env_options(worker_p, suppress_default=True)
    worker_p.add_argument(
        "--server",
        default=_env_str("WILDSTRING_SERVER_URL"),
        help="WildString server base URL (or WILDSTRING_SERVER_URL).",
    )
    worker_p.add_argument(
        "--token",
        default=_env_str("WILDSTRING_WORKER_TOKEN"),
        help="Worker bearer token (or WILDSTRING_WORKER_TOKEN).",
    )
    worker_p.add_argument(
        "--worker-name",
        default=_env_str("WILDSTRING_WORKER_NAME") or socket.gethostname(),
        help="Worker node identifier.",
    )
    worker_p.add_argument("--once", action="store_true", help="Claim at most one cycle and exit.")
    worker_p.add_argument(
        "--job-types",
        default=_env_str("WILDSTRING_WORKER_JOB_TYPES", "auto"),
        help="Default auto enables audio jobs and text_embed when installed. Use an explicit comma-separated list to enable ebook_tts or ebook_translate.",
    )
    worker_p.add_argument(
        "--tts-model",
        default=os.getenv("WILDSTRING_WORKER_TTS_MODEL", DEFAULT_TTS_MODEL),
        help="Public ebook_tts model ID (default: %(default)s).",
    )
    worker_p.add_argument(
        "--tts-model-path",
        default=_env_str("WILDSTRING_WORKER_TTS_MODEL_PATH"),
        help="Local ZONOS3 GGUF directory, hf://org/repo or modelscope://org/repo.",
    )
    worker_p.add_argument(
        "--zonos3-cli",
        default=_env_str("WILDSTRING_WORKER_ZONOS3_CLI", "zonos3-cli"),
        help="ZONOS3 GGUF executable name or path.",
    )
    worker_p.add_argument(
        "--zonos3-timeout-sec",
        type=float,
        default=_env_float("WILDSTRING_WORKER_ZONOS3_TIMEOUT_SEC", DEFAULT_SUBPROCESS_TIMEOUT_SEC),
        help="Timeout in seconds for each zonos3-cli/ffmpeg subprocess (default: %(default)s).",
    )
    worker_p.add_argument(
        "--translation-model",
        default=os.getenv("WILDSTRING_WORKER_TRANSLATION_MODEL", DEFAULT_TRANSLATION_MODEL),
        help="Public ebook_translate model ID (default: %(default)s).",
    )
    worker_p.add_argument(
        "--translation-model-path",
        default=_env_str("WILDSTRING_WORKER_TRANSLATION_MODEL_PATH"),
        help="Local Hy-MT3 Transformers model directory.",
    )
    worker_p.add_argument(
        "--translation-base-url",
        default=_env_str("WILDSTRING_WORKER_TRANSLATION_BASE_URL"),
        help="Use this trusted OpenAI-compatible server instead of local Transformers.",
    )
    worker_p.add_argument(
        "--poll-interval",
        type=float,
        default=_env_float("WILDSTRING_POLL_INTERVAL", 30.0),
        help="Idle polling interval in seconds (or WILDSTRING_POLL_INTERVAL).",
    )
    worker_p.add_argument(
        "--idle-unload-sec",
        type=float,
        default=_env_float("WILDSTRING_IDLE_UNLOAD_SEC", 120.0),
        help="Unload models from GPU/RAM after idle seconds (or WILDSTRING_IDLE_UNLOAD_SEC).",
    )
    worker_p.add_argument(
        "--lease-heartbeat-sec",
        type=float,
        default=_env_float("WILDSTRING_LEASE_HEARTBEAT_SEC", 60.0),
        help="Background lease-heartbeat interval in seconds (or WILDSTRING_LEASE_HEARTBEAT_SEC).",
    )
    worker_p.add_argument(
        "--status-host",
        default=_env_str("WILDSTRING_STATUS_HOST", "127.0.0.1"),
        help="Bind host for optional read-only status web UI (default: 127.0.0.1; set 0.0.0.0 or Tailscale IP to access remotely).",
    )
    worker_p.add_argument(
        "--status-port",
        type=int,
        default=_env_int("WILDSTRING_STATUS_PORT", 0),
        help="Bind port for optional read-only status web UI (0 disables; or WILDSTRING_STATUS_PORT).",
    )
    worker_p.add_argument(
        "--lyrics-separator",
        default=_env_str("WILDSTRING_LYRICS_SEPARATOR", DEFAULT_VOCAL_SEPARATOR),
        choices=["demucs", "none"],
        help="Vocal separator for lyrics_align jobs (default: demucs).",
    )
    worker_p.add_argument(
        "--lyrics-aligner",
        default=_env_str("WILDSTRING_LYRICS_ALIGNER", DEFAULT_LYRICS_ALIGNER),
        choices=["auto", "w2v-zh", "mms-fa"],
        help="CTC aligner backend for lyrics_align jobs (default: auto).",
    )
    worker_p.add_argument(
        "--lyrics-zh-model",
        default=_env_str("WILDSTRING_LYRICS_ZH_MODEL", DEFAULT_W2V_ZH_MODEL),
        help="Hugging Face repo ID or local path for Chinese CTC aligner.",
    )
    worker_p.add_argument(
        "--no-after-chunk",
        action="store_true",
        default=_env_bool("WILDSTRING_DISABLE_AFTER_CHUNK", False),
        help="Disable priority lyrics preemption at podcast chunk boundaries.",
    )
    worker_p.add_argument(
        "--prefetch",
        dest="prefetch",
        action="store_true",
        default=_env_bool("WILDSTRING_WORKER_PREFETCH", False),
        help="Enable bounded 1-slot background prefetching for podcast and audiobook jobs.",
    )
    worker_p.add_argument(
        "--no-prefetch",
        dest="prefetch",
        action="store_false",
        help="Explicitly disable bounded 1-slot background prefetching.",
    )
    worker_p.add_argument(
        "--max-chunk-retries",
        type=int,
        default=_env_int("WILDSTRING_MAX_CHUNK_RETRIES", 2),
        help="Maximum targeted retries per anomalous transcription chunk (default: 2).",
    )
    worker_p.add_argument(
        "--no-vocal-cache",
        action="store_true",
        default=_env_bool("WILDSTRING_DISABLE_VOCAL_CACHE", False),
        help="Disable bounded local cache for separated vocal stems.",
    )
    worker_p.add_argument(
        "--tuning-mode",
        default=_env_str("WILDSTRING_TUNING_MODE", "auto"),
        choices=["auto", "bounded", "fixed"],
        help="Local hardware tuning mode: auto, bounded, fixed (default: auto).",
    )
    worker_p.add_argument(
        "--tuning-preference",
        default=_env_str("WILDSTRING_TUNING_PREFERENCE", "auto"),
        choices=["auto", "batch", "interactive"],
        help="Local tuning preference: auto, batch (360s+prefetch), interactive (180s+prefetch).",
    )
    worker_p.add_argument(
        "--vram-limit-mib",
        type=int,
        default=_env_optional_int("WILDSTRING_VRAM_LIMIT_MIB", None),
        help="Optional local GPU VRAM budget in MiB for bounded/auto tuning.",
    )
    worker_p.add_argument(
        "--wait-limit-sec",
        type=float,
        default=_env_float("WILDSTRING_WAIT_LIMIT_SEC", None),
        help="Optional target max single-song wait in seconds (bounds chunk length downward only).",
    )
    _add_backend_options(worker_p)
    worker_p.add_argument(
        "--embed-batch-size",
        type=int,
        default=DEFAULT_EMBED_BATCH_SIZE,
        help="Maximum texts per inference batch (default: %(default)s).",
    )

    embed_p = sub.add_parser("embed-text", help="Measure query/document cosine similarity locally.")
    _add_env_options(embed_p, suppress_default=True)
    embed_p.add_argument("--query", required=True)
    embed_p.add_argument("--document", required=True)
    embed_p.add_argument("--instruction", help="Retrieval instruction for the query.")
    embed_p.add_argument("--device", default=_env_str("WILDSTRING_DEVICE", "auto"))
    embed_p.add_argument("--dtype", default=_env_str("WILDSTRING_DTYPE", "auto"))
    for command in (worker_p, embed_p):
        command.add_argument(
            "--embed-model",
            help="Qwen3-Embedding-0.6B directory or Hugging Face repo ID (WILDSTRING_EMBED_MODEL).",
        )

    align_p = sub.add_parser(
        "align-lyrics",
        help="Force-align static lyrics or calibrate an existing LRC against a song audio file.",
    )
    _add_env_options(align_p, suppress_default=True)
    align_p.add_argument("audio", type=Path, help="Input song audio file path.")
    align_p.add_argument(
        "--lyrics",
        type=Path,
        required=True,
        help="Path to plain static lyrics (.txt) or existing LRC (.lrc) to calibrate.",
    )
    align_p.add_argument("--out-dir", type=Path, default=None, help="Output directory.")
    align_p.add_argument(
        "--separator",
        default=_env_str("WILDSTRING_LYRICS_SEPARATOR", DEFAULT_VOCAL_SEPARATOR),
        choices=["demucs", "none"],
        help="Vocal separator backend (default: demucs).",
    )
    align_p.add_argument(
        "--aligner",
        default=_env_str("WILDSTRING_LYRICS_ALIGNER", DEFAULT_LYRICS_ALIGNER),
        choices=["auto", "w2v-zh", "mms-fa"],
        help="CTC aligner backend (default: auto -> w2v-zh for Chinese, mms-fa otherwise).",
    )
    align_p.add_argument(
        "--zh-model",
        default=_env_str("WILDSTRING_LYRICS_ZH_MODEL", DEFAULT_W2V_ZH_MODEL),
        help="Hugging Face repo ID or local path for Chinese CTC aligner.",
    )
    align_p.add_argument(
        "--language",
        default=None,
        help="Optional language override (auto, zh, en, multilingual).",
    )
    align_p.add_argument("--title", default=None, help="Optional song title for header filtering.")
    align_p.add_argument(
        "--artist",
        action="append",
        default=None,
        help="Optional artist name for header filtering (repeatable).",
    )
    align_p.add_argument(
        "--bilingual-interleaved",
        action="store_true",
        help="Treat alternating lines as original + translation pairs.",
    )
    align_p.add_argument(
        "--lead-ms",
        type=int,
        default=0,
        help="Optional visual lead-in offset in ms (e.g. 80-100ms for player display).",
    )
    align_p.add_argument(
        "--device",
        default=_env_str("WILDSTRING_DEVICE", "auto"),
        help="Compute device: auto, cuda, mps, cpu.",
    )
    align_p.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep separated vocal stem WAV in output directory.",
    )

    check_p = sub.add_parser("check", help="Print runtime, device, ffmpeg, and engine diagnostics.")
    _add_env_options(check_p, suppress_default=True)
    return parser


def _build_backends(
    args: argparse.Namespace,
    runtime: WorkerRuntime,
    *,
    need_engine: bool = True,
) -> tuple[TranscriptionEngine | ChunkTranscriber | None, VoiceprintBackend | None]:
    engine: TranscriptionEngine | ChunkTranscriber | None = None
    if need_engine:
        engine_name = args.engine or args.backend or "moss-hf"
        try:
            engine = create_engine(
                engine_name,
                runtime=runtime,
                model_source=args.model,
                vllm_base_url=args.vllm_base_url,
                vllm_model=args.vllm_model,
                vllm_api_key=args.vllm_api_key,
                vllm_timeout=args.vllm_timeout,
                revision=args.revision,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    voiceprint_extractor: VoiceprintBackend | None = None
    if not args.no_voiceprint:
        vp_model = args.voiceprint_model or args.ecapa_model
        voiceprint_extractor = create_voiceprint_extractor(
            args.voiceprint_backend,
            model_source=vp_model,
            device=runtime.voiceprint_device,
            num_threads=args.voiceprint_threads,
        )
    return engine, voiceprint_extractor


def _run_check() -> dict[str, Any]:
    ffmpeg_bin, ffprobe_bin = detect_ffmpeg()
    modules = {
        name: importlib.util.find_spec(name) is not None
        for name in (
            "numpy",
            "soundfile",
            "httpx",
            "sherpa_onnx",
            "torch",
            "torchaudio",
            "transformers",
            "demucs",
            "pypinyin",
            "speechbrain",
        )
    }
    torch_info: dict[str, Any] = {"installed": modules["torch"]}
    if modules["torch"]:
        import torch

        torch_info.update(
            {
                "version": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "mps_available": bool(
                    hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                ),
            }
        )
    runtime = resolve_runtime()
    campplus_path = resolve_onnx_voiceprint_path(
        None,
        env_var="WILDSTRING_CAMPPLUS_MODEL",
        filename=DEFAULT_CAMPPLUS_MODEL_FILE,
    )
    wespeaker_path = resolve_onnx_voiceprint_path(
        None,
        env_var="WILDSTRING_WESPEAKER_MODEL",
        filename=DEFAULT_WESPEAKER_LM_MODEL_FILE,
    )
    return {
        "version": __version__,
        "protocol_version": PROTOCOL_VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "ffmpeg": ffmpeg_bin,
        "ffprobe": ffprobe_bin,
        "modules": modules,
        "torch": torch_info,
        "runtime": {
            "device": runtime.device,
            "dtype": runtime.dtype,
            "chunk_target_sec": runtime.chunk_target_sec,
            "voiceprint_device": runtime.voiceprint_device,
        },
        "engines": list_engines(),
        "voiceprint_backends": list_voiceprint_backends(),
        "cache_dir": str(default_cache_dir()),
        "models": {
            "moss": resolve_model_source(
                None,
                env_var="WILDSTRING_TRANSCRIBE_MODEL",
                cache_subdir="moss-transcribe-diarize",
                default_repo_id=DEFAULT_TRANSCRIPTION_MODEL,
            ),
            "campplus_onnx": {
                "path": str(campplus_path),
                "cached": campplus_path.is_file(),
            },
            "wespeaker_lm_onnx": {
                "path": str(wespeaker_path),
                "cached": wespeaker_path.is_file(),
            },
            "ecapa": resolve_model_source(
                None,
                env_var="WILDSTRING_ECAPA_MODEL",
                cache_subdir="spkrec-ecapa-voxceleb",
                default_repo_id=DEFAULT_ECAPA_SOURCE,
            ),
        },
    }


def _cmd_local(args: argparse.Namespace) -> int:
    audio_path = args.audio.expanduser()
    if not audio_path.is_file():
        raise SystemExit(f"Audio file not found: {audio_path}")

    formats = _parse_formats(args.formats)
    out_dir = (
        args.out_dir.expanduser() if args.out_dir is not None else Path("out") / audio_path.stem
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    runtime = resolve_runtime(
        device=args.device,
        dtype=args.dtype,
        chunk_target_sec=args.chunk_sec,
        voiceprint_device=args.voiceprint_device,
    )
    hotwords = _split_hotwords(args.hotwords, args.hotwords_file)
    transcriber, voiceprint_extractor = _build_backends(args, runtime, need_engine=True)
    if transcriber is None:
        raise SystemExit("Transcription engine is required for local mode")

    try:
        payload = run_transcription_pipeline(
            audio_path,
            transcriber,
            runtime,
            voiceprint_extractor=voiceprint_extractor,
            hotwords=hotwords or None,
            prompt=args.prompt,
            chunk_target_sec=args.chunk_sec,
            overlap_sec=args.overlap_sec,
            work_dir=(out_dir / "work") if args.keep_temp else None,
            keep_temp=args.keep_temp,
            resolve_speakers_locally=not args.no_local_naming,
        )
    finally:
        transcriber.unload()
        if voiceprint_extractor is not None:
            voiceprint_extractor.unload()

    files_written: dict[str, str] = {}
    player_rows = validate_player_segments(payload.segments)
    if "json" in formats:
        segments_path = out_dir / "segments.json"
        result_path = out_dir / "result.json"
        segments_path.write_text(export_segments_json(payload.segments), encoding="utf-8")
        result_path.write_text(
            json.dumps(payload.to_local_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        files_written["segments_file"] = str(segments_path)
        files_written["result_file"] = str(result_path)
    if "srt" in formats:
        srt_path = out_dir / "subtitle.srt"
        srt_path.write_text(export_srt(payload.segments), encoding="utf-8")
        files_written["srt_file"] = str(srt_path)
    if "txt" in formats:
        txt_path = out_dir / "transcript.txt"
        txt_path.write_text(export_txt(payload.segments), encoding="utf-8")
        files_written["txt_file"] = str(txt_path)

    summary = {
        "audio": str(audio_path),
        "out_dir": str(out_dir),
        **files_written,
        "segments": len(player_rows),
        "clusters": len(payload.cluster_embeddings),
        "cue_seeds": [s.name for s in payload.cue_seeds],
        "metrics": payload.metrics.to_dict(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_align_lyrics(args: argparse.Namespace) -> int:
    audio_path = args.audio.expanduser()
    if not audio_path.is_file():
        raise SystemExit(f"Audio file not found: {audio_path}")
    lyrics_path = args.lyrics.expanduser()
    if not lyrics_path.is_file():
        raise SystemExit(f"Lyrics file not found: {lyrics_path}")

    lyrics_text = lyrics_path.read_text(encoding="utf-8")
    out_dir = (
        args.out_dir.expanduser()
        if args.out_dir is not None
        else Path("out") / f"{audio_path.stem}-lyrics"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    runtime = resolve_runtime(device=args.device)
    separator = create_vocal_separator(args.separator, device=runtime.device)
    aligner = create_lyrics_aligner(
        args.aligner,
        device=runtime.device,
        zh_model=args.zh_model,
    )
    try:
        result = run_lyrics_alignment_pipeline(
            audio_path,
            lyrics_text,
            runtime,
            separator=separator,
            aligner=aligner,
            title=args.title,
            artists=args.artist,
            language=args.language,
            bilingual_interleaved=bool(args.bilingual_interleaved),
            lead_ms=max(0, int(args.lead_ms)),
            work_dir=(out_dir / "work") if args.keep_temp else None,
            keep_temp=bool(args.keep_temp),
        )
    finally:
        separator.unload()
        aligner.unload()

    lrc_path = out_dir / "aligned.lrc"
    elrc_path = out_dir / "aligned.elrc"
    bundle_path = out_dir / "wildstring_lyrics.json"
    lrc_path.write_text(export_lrc(result), encoding="utf-8")
    elrc_path.write_text(export_enhanced_lrc(result), encoding="utf-8")
    bundle_path.write_text(
        json.dumps(result.to_wildstring_bundle(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "audio": str(audio_path),
        "lyrics": str(lyrics_path),
        "out_dir": str(out_dir),
        "lrc_file": str(lrc_path),
        "elrc_file": str(elrc_path),
        "bundle_file": str(bundle_path),
        "calibration": result.calibration.to_dict() if result.calibration is not None else None,
        "metrics": result.metrics.to_dict(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _argv_has_flag(argv: Sequence[str], flag: str) -> bool:
    for token in argv:
        if token == "--":
            break
        if token == flag or token.startswith(f"{flag}="):
            return True
    return False


def _resolve_tuning_field_sources(
    raw_argv: Sequence[str],
    pre_env_keys: set[str],
    loaded_env_keys: dict[str, str],
) -> dict[str, str]:
    mapping: tuple[tuple[str, tuple[str, ...], str], ...] = (
        ("tuning_mode", ("--tuning-mode",), "WILDSTRING_TUNING_MODE"),
        ("tuning_preference", ("--tuning-preference",), "WILDSTRING_TUNING_PREFERENCE"),
        ("prefetch", ("--prefetch", "--no-prefetch"), "WILDSTRING_WORKER_PREFETCH"),
        ("idle_unload_sec", ("--idle-unload-sec",), "WILDSTRING_IDLE_UNLOAD_SEC"),
        ("chunk_target_sec", ("--chunk-sec",), "WILDSTRING_CHUNK_SEC"),
        ("vram_limit_mib", ("--vram-limit-mib",), "WILDSTRING_VRAM_LIMIT_MIB"),
        ("wait_limit_sec", ("--wait-limit-sec",), "WILDSTRING_WAIT_LIMIT_SEC"),
    )
    sources: dict[str, str] = {}
    for field_name, flags, env_key in mapping:
        if any(_argv_has_flag(raw_argv, flag) for flag in flags):
            sources[field_name] = "cli"
        elif env_key in pre_env_keys and os.environ.get(env_key, "").strip():
            sources[field_name] = "env"
        elif env_key in loaded_env_keys and loaded_env_keys[env_key].strip():
            sources[field_name] = "file"
        else:
            sources[field_name] = "default"
    return sources


def _check_hf_dependencies(job_type: str, *, auto: bool = False) -> bool:
    missing = [m for m in ("torch", "transformers") if importlib.util.find_spec(m) is None]
    if not missing:
        return True
    message = (
        f"{job_type} requires {', '.join(missing)}. Install with `uv sync --frozen --extra hf`."
    )
    if not auto:
        raise SystemExit(message)
    LOGGER.warning("Skipping %s", message)
    return False


def _cmd_embed_text(args: argparse.Namespace) -> int:
    _check_hf_dependencies("text_embed")
    if not args.query.strip() or not args.document.strip():
        raise SystemExit("--query and --document must be non-empty")
    runtime = resolve_runtime(device=args.device, dtype=args.dtype)
    embedder = TextEmbedder(runtime, args.embed_model)
    items = [
        TextEmbedItem("q", args.query, "query", args.instruction),
        TextEmbedItem("d", args.document, "document"),
    ]
    started = time.monotonic()
    try:
        query, document = embedder.encode(items)
        result = {
            "embedding_model": embedder.model_id,
            "embedding_dim": len(query),
            "device": runtime.device,
            "dtype": runtime.dtype,
            "cosine_similarity": float(query @ document),
            "elapsed_sec": round(time.monotonic() - started, 6),
        }
    finally:
        embedder.unload()
    print(json.dumps(result, ensure_ascii=False))
    return 0


def _cmd_worker(
    args: argparse.Namespace,
    *,
    tuning_field_sources: dict[str, str] | None = None,
) -> int:
    if not args.server:
        raise SystemExit("--server (or WILDSTRING_SERVER_URL) is required for worker mode")
    if not args.token:
        raise SystemExit("--token (or WILDSTRING_WORKER_TOKEN) is required for worker mode")

    job_types = _parse_job_types(args.job_types, no_voiceprint=args.no_voiceprint)
    auto = args.job_types.strip().lower() == "auto"
    if "text_embed" in job_types and not _check_hf_dependencies("text_embed", auto=auto):
        job_types = tuple(job for job in job_types if job != "text_embed")
    if args.embed_batch_size < 1:
        raise SystemExit("--embed-batch-size must be positive")
    if auto:
        modules = ["torch", "torchaudio", "transformers", "pypinyin"]
        if args.lyrics_separator == "demucs":
            modules.append("demucs")
        missing = [name for name in modules if importlib.util.find_spec(name) is None]
        if missing:
            LOGGER.warning(
                "Skipping lyrics_align (missing %s). Install the lyrics-align extra.",
                ", ".join(missing),
            )
            job_types = tuple(job for job in job_types if job != "lyrics_align")
    need_engine = "transcribe" in job_types or "audiobook" in job_types
    if "transcribe" not in job_types and "voiceprint_only" not in job_types:
        args.no_voiceprint = True
    need_lyrics = "lyrics_align" in job_types
    runtime = resolve_runtime(
        device=args.device,
        dtype=args.dtype,
        chunk_target_sec=args.chunk_sec,
        voiceprint_device=args.voiceprint_device,
    )
    ebook_tts = None
    ebook_translator = None
    try:
        if "ebook_tts" in job_types:
            model = ebook_model_id(args.tts_model)
            cli = shutil.which(args.zonos3_cli)
            if not cli:
                raise SystemExit("ebook_tts requires zonos3-cli on PATH or --zonos3-cli PATH")
            ebook_tts = Zonos3Backend(
                model,
                cli=cli,
                model_path=args.tts_model_path,
                device=args.device,
                timeout_sec=args.zonos3_timeout_sec,
            )
        if "ebook_translate" in job_types:
            model = ebook_model_id(args.translation_model)
            if not args.translation_base_url:
                _check_hf_dependencies("ebook_translate")
            ebook_translator = HyMt3TranslatorBackend(
                runtime,
                model,
                model_path=args.translation_model_path,
                base_url=args.translation_base_url,
            )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    transcriber, voiceprint_extractor = _build_backends(args, runtime, need_engine=need_engine)
    lyrics_separator = (
        create_vocal_separator(args.lyrics_separator, device=runtime.device)
        if need_lyrics
        else None
    )
    lyrics_aligner = (
        create_lyrics_aligner(
            args.lyrics_aligner,
            device=runtime.device,
            zh_model=args.lyrics_zh_model,
        )
        if need_lyrics
        else None
    )
    config = WorkerConfig(
        server_url=args.server,
        token=args.token,
        worker_name=args.worker_name,
        once=bool(args.once),
        poll_interval_sec=args.poll_interval,
        idle_unload_sec=args.idle_unload_sec,
        lease_heartbeat_sec=args.lease_heartbeat_sec,
        overlap_sec=args.overlap_sec,
        chunk_target_sec=args.chunk_sec,
        job_types=job_types,
        embed_batch_size=args.embed_batch_size,
        status_host=args.status_host,
        status_port=args.status_port,
        enable_after_chunk=not bool(args.no_after_chunk),
        enable_prefetch=bool(args.prefetch),
        max_chunk_retries=max(0, int(args.max_chunk_retries)),
        vocal_cache_enabled=not bool(args.no_vocal_cache),
        tuning_mode=args.tuning_mode,
        tuning_preference=args.tuning_preference,
        vram_limit_mib=args.vram_limit_mib,
        wait_limit_sec=args.wait_limit_sec,
        tuning_field_sources=tuning_field_sources,
        tuning_profile_path=default_cache_dir() / "tuning_profiles.json",
    )
    client = WildStringWorkerClient(
        server_url=config.server_url,
        token=config.token,
        worker_name=config.worker_name,
        timeout=config.request_timeout_sec,
        download_timeout=config.download_timeout_sec,
    )
    try:
        return run_worker_loop(
            config,
            client,
            transcriber,
            runtime,
            voiceprint_extractor=voiceprint_extractor,
            lyrics_separator=lyrics_separator,
            lyrics_aligner=lyrics_aligner,
            text_embedder=TextEmbedder(runtime, args.embed_model)
            if "text_embed" in job_types
            else None,
            ebook_tts=ebook_tts,
            ebook_translator=ebook_translator,
        )
    except WorkerAuthError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except WorkerProtocolUpgradeError as exc:
        print(f"Protocol upgrade required: {exc}", file=sys.stderr)
        return 3
    finally:
        client.close()


def _configure_logging(log_level: str) -> None:
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if level > logging.DEBUG:
        # Suppress noisy per-request HTTPX polling/heartbeat/HF-hub logs unless --log-level DEBUG.
        for noisy_logger in ("httpx", "httpcore", "httpx2", "httpcore2"):
            logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def _warn_env_file_permissions(env_path: Path, loaded_keys: dict[str, str]) -> None:
    if os.name != "posix" or "WILDSTRING_WORKER_TOKEN" not in loaded_keys:
        return
    try:
        mode = env_path.stat().st_mode
    except OSError:
        return
    if mode & 0o077:
        LOGGER.warning(
            "Env file %s contains WILDSTRING_WORKER_TOKEN and is readable by group/others; "
            "run `chmod 600 %s` to tighten permissions.",
            env_path,
            env_path,
        )


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    pre_env_keys = set(os.environ.keys())
    explicit_env_file, no_env_file = _extract_env_file_flags(raw_argv)
    loaded_env_path, loaded_env_keys = load_env_file(explicit_env_file, no_env_file=no_env_file)
    tuning_field_sources = _resolve_tuning_field_sources(raw_argv, pre_env_keys, loaded_env_keys)

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    _configure_logging(args.log_level)

    if loaded_env_path is not None:
        if args.command != "check":
            LOGGER.info(
                "Loaded %d env default(s) from %s",
                len(loaded_env_keys),
                loaded_env_path,
            )
        _warn_env_file_permissions(loaded_env_path, loaded_env_keys)

    if args.command == "check":
        print(json.dumps(_run_check(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "local":
        return _cmd_local(args)
    if args.command == "embed-text":
        return _cmd_embed_text(args)
    if args.command == "align-lyrics":
        return _cmd_align_lyrics(args)
    if args.command == "worker":
        return _cmd_worker(args, tuning_field_sources=tuning_field_sources)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
