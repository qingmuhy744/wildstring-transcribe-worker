"""Command-line entrypoint for local transcription and WildString worker daemon."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import platform
import re
import socket
import sys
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
from wildstring_transcribe.engines.base import ChunkTranscriber, TranscriptionEngine
from wildstring_transcribe.engines.registry import create_engine, list_engines
from wildstring_transcribe.exporters import export_segments_json, export_srt, export_txt
from wildstring_transcribe.pipeline import run_transcription_pipeline
from wildstring_transcribe.runtime import (
    WorkerRuntime,
    default_cache_dir,
    default_config_dir,
    detect_ffmpeg,
    resolve_model_source,
    resolve_runtime,
)
from wildstring_transcribe.schemas import validate_player_segments
from wildstring_transcribe.voiceprint import (
    VoiceprintBackend,
    create_voiceprint_extractor,
    list_voiceprint_backends,
    resolve_onnx_voiceprint_path,
)
from wildstring_transcribe.worker import (
    WildStringWorkerClient,
    WorkerAuthError,
    WorkerConfig,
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
        return ("transcribe",) if no_voiceprint else ("transcribe", "voiceprint_only")
    valid = {"transcribe", "voiceprint_only"}
    chosen: list[str] = []
    for part in raw.split(","):
        jt = part.strip().lower()
        if not jt:
            continue
        if jt not in valid:
            raise SystemExit(
                f"Unsupported job type {jt!r}; choose from transcribe, voiceprint_only"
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
        help="Comma-separated job types to claim: auto, transcribe, voiceprint_only.",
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
    _add_backend_options(worker_p)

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
            "transformers",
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


def _cmd_worker(args: argparse.Namespace) -> int:
    if not args.server:
        raise SystemExit("--server (or WILDSTRING_SERVER_URL) is required for worker mode")
    if not args.token:
        raise SystemExit("--token (or WILDSTRING_WORKER_TOKEN) is required for worker mode")

    job_types = _parse_job_types(args.job_types, no_voiceprint=args.no_voiceprint)
    need_engine = "transcribe" in job_types
    runtime = resolve_runtime(
        device=args.device,
        dtype=args.dtype,
        chunk_target_sec=args.chunk_sec,
        voiceprint_device=args.voiceprint_device,
    )
    transcriber, voiceprint_extractor = _build_backends(args, runtime, need_engine=need_engine)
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
        status_host=args.status_host,
        status_port=args.status_port,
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
        )
    except WorkerAuthError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    finally:
        client.close()


def _configure_logging(log_level: str) -> None:
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if level > logging.DEBUG:
        # Suppress noisy per-request HTTPX polling/heartbeat logs unless --log-level DEBUG.
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)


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
    explicit_env_file, no_env_file = _extract_env_file_flags(raw_argv)
    loaded_env_path, loaded_env_keys = load_env_file(explicit_env_file, no_env_file=no_env_file)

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
    if args.command == "worker":
        return _cmd_worker(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
