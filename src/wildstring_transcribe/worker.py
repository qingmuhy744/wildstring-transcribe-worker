"""Stateless HTTP pull worker client and lease-heartbeat execution loop."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import logging
import math
import mimetypes
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from wildstring_transcribe import PROTOCOL_VERSION
from wildstring_transcribe.chunking import normalize_to_wav16k, probe_duration
from wildstring_transcribe.ebook_translate import EbookTranslationTooLong, EbookTranslatorBackend
from wildstring_transcribe.ebook_tts import (
    EbookAudioTooLarge,
    EbookTtsBackend,
    EbookTtsTimeoutError,
)
from wildstring_transcribe.engines.base import ChunkTranscriber, TranscriptionEngine
from wildstring_transcribe.lyrics_align import (
    LyricsAlignerBackend,
    VocalSeparator,
    VocalStemCache,
    run_lyrics_alignment_pipeline,
)
from wildstring_transcribe.pipeline import (
    ensure_transcription_engine,
    run_transcription_pipeline,
    run_voiceprint_pipeline,
)
from wildstring_transcribe.runtime import WorkerRuntime, get_peak_vram_mib, reset_peak_vram
from wildstring_transcribe.schemas import (
    EBOOK_JOB_TYPES,
    AudioTruncatedError,
    ClaimedJob,
    CompletePayload,
    EbookPayload,
    JobCancelledError,
    PipelineMetrics,
    TextEmbedPayload,
)
from wildstring_transcribe.status_web import (
    StatusWebServer,
    WorkerStatusTracker,
    sample_gpu_telemetry,
    warm_gpu_telemetry,
)
from wildstring_transcribe.text_embed import TextEmbedder
from wildstring_transcribe.tuning import (
    HardwareFingerprint,
    ResolvedTuning,
    TuningProfileStore,
    build_worker_telemetry,
    record_job_outcome,
    resolve_tuning,
)
from wildstring_transcribe.voiceprint import VoiceprintBackend

LOGGER = logging.getLogger(__name__)

DEFAULT_JOB_TYPES = ("transcribe", "audiobook", "voiceprint_only", "lyrics_align", "text_embed")
SUPPORTED_JOB_TYPES = DEFAULT_JOB_TYPES + EBOOK_JOB_TYPES
TEXT_JOB_TYPES = ("text_embed", *EBOOK_JOB_TYPES)
DEFAULT_EMBED_BATCH_SIZE = 8
ASR_JOB_TYPES = {"transcribe", "audiobook"}
MAX_AUDIO_BYTES = 1024 * 1024 * 1024
SUPPORTED_AUDIO_CODECS = ("opus", "ogg", "mp3", "m4a", "aac", "flac", "wav")
_RETRYABLE_HTTP_STATUS = frozenset({429, 500, 502, 503, 504})

_CONTENT_TYPE_EXT = {
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/flac": ".flac",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
}


class WorkerAuthError(RuntimeError):
    """Raised when the WildString server rejects the worker token."""


class WorkerProtocolUpgradeError(RuntimeError):
    """Raised when the server returns HTTP 426 Upgrade Required for protocol mismatch."""


class WorkerUnsupportedJobTypesError(RuntimeError):
    """Raised when an older server rejects claimed capabilities with invalid_worker_job_types."""


def _is_invalid_worker_job_types(resp: Any) -> bool:
    if resp.status_code != 422:
        return False
    try:
        code = resp.json()
    except ValueError:
        return "invalid_worker_job_types" in (resp.text or "")
    if isinstance(code, dict):
        code = code.get("code") or code.get("error_code") or code.get("error") or code.get("detail")
        if isinstance(code, dict):
            code = code.get("code")
    if isinstance(code, str):
        return code == "invalid_worker_job_types"
    return "invalid_worker_job_types" in (resp.text or "")


def _check_worker_auth(resp: Any) -> None:
    """Only explicit worker credential errors are fatal outside /claim."""
    if resp.status_code < 400:
        return
    try:
        code = resp.json()
    except ValueError:
        code = resp.text.strip()
    if isinstance(code, dict):
        code = code.get("code") or code.get("error_code") or code.get("error") or code.get("detail")
        if isinstance(code, dict):
            code = code.get("code")
    if code in ("invalid_worker_token", "worker_auth_required"):
        raise WorkerAuthError(f"Worker authentication failed ({code})")


class WorkerJobError(RuntimeError):
    """Structured job execution error carrying a protocol error_code and retryability."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "worker_internal_error",
        retryable: bool = True,
    ):
        super().__init__(message)
        self.error_code = error_code
        self.retryable = bool(retryable)


def _classify_job_error(exc: Exception) -> tuple[str, bool]:
    if isinstance(exc, WorkerJobError):
        return exc.error_code, exc.retryable
    if isinstance(exc, AudioTruncatedError):
        return "audio_decode_failed", True
    if isinstance(exc, EbookAudioTooLarge):
        return "upload_failed", False
    if isinstance(exc, EbookTranslationTooLong):
        return "invalid_ebook_translate_job", False
    if isinstance(exc, EbookTtsTimeoutError):
        return "worker_internal_error", False
    if isinstance(exc, httpx.TransportError):
        return "network_error", True
    if isinstance(exc, subprocess.CalledProcessError):
        return "audio_decode_failed", False
    msg = str(exc).lower()
    if "out of memory" in msg or "cuda oom" in msg:
        return "inference_oom", True
    return "worker_internal_error", True


@dataclass(slots=True, frozen=True)
class DownloadResult:
    """Downloaded audio path with provenance, transfer size, and SHA-256 digest."""

    path: Path
    audio_source: str
    downloaded_bytes: int
    sha256: str


@dataclass(slots=True)
class WorkerConfig:
    """Configuration for the WildString transcription pull worker."""

    server_url: str
    token: str
    worker_name: str
    once: bool = False
    poll_interval_sec: float = 30.0
    idle_unload_sec: float = 120.0
    lease_heartbeat_sec: float = 60.0
    request_timeout_sec: float = 60.0
    download_timeout_sec: float = 300.0
    overlap_sec: float = 15.0
    chunk_target_sec: float | None = None
    max_audio_bytes: int = MAX_AUDIO_BYTES
    job_types: tuple[str, ...] = DEFAULT_JOB_TYPES
    status_host: str = "127.0.0.1"
    status_port: int = 0
    enable_after_chunk: bool = True
    enable_prefetch: bool = False
    max_chunk_retries: int = 2
    vocal_cache_enabled: bool = True
    vocal_cache_dir: Path | None = None
    tuning_mode: str = "auto"
    tuning_preference: str = "auto"
    vram_limit_mib: int | None = None
    wait_limit_sec: float | None = None
    tuning_field_sources: dict[str, str] | None = None
    tuning_profile_path: Path | None = None
    telemetry_enabled: bool = True
    embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE


def _origin_tuple(url: str) -> tuple[str, str, int]:
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if parts.port is not None:
        port = parts.port
    elif scheme == "https":
        port = 443
    elif scheme == "http":
        port = 80
    else:
        port = 0
    return scheme, host, port


def _same_origin(url_a: str, url_b: str) -> bool:
    return _origin_tuple(url_a) == _origin_tuple(url_b)


def _validate_http_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        raise RuntimeError(f"Unsupported or invalid audio URL scheme: {url!r}")
    return url


def _is_non_public_ip(raw_ip: str) -> bool:
    ip = ipaddress.ip_address(raw_ip)
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_public_http_url(url: str, *, resolve_dns: bool = False) -> str:
    """Validate that a public RSS CDN URL does not target private/loopback/internal hosts."""
    _validate_http_url(url)
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").rstrip(".").lower()
    if (
        not host
        or host == "localhost"
        or host.endswith(".local")
        or host.endswith(".internal")
        or host.endswith(".localhost")
    ):
        raise RuntimeError(f"Refusing non-public CDN host: {host!r}")
    try:
        if _is_non_public_ip(host):
            raise RuntimeError(f"Refusing non-public CDN IP: {host!r}")
        return url
    except ValueError:
        pass
    if resolve_dns:
        port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise RuntimeError(f"DNS resolution failed for CDN host {host!r}: {exc}") from exc
        for info in infos:
            sockaddr = info[4]
            if sockaddr and _is_non_public_ip(str(sockaddr[0])):
                raise RuntimeError(
                    f"Refusing CDN host {host!r} resolving to non-public IP {sockaddr[0]!r}"
                )
    return url


def _guess_extension(url: str, content_type: str | None) -> str:
    if content_type:
        ct = content_type.split(";", 1)[0].strip().lower()
        if ct in _CONTENT_TYPE_EXT:
            return _CONTENT_TYPE_EXT[ct]
        guessed = mimetypes.guess_extension(ct)
        if guessed:
            return guessed
    path = urllib.parse.urlsplit(url).path
    suffix = Path(path).suffix.lower()
    if suffix and len(suffix) <= 8:
        return suffix
    return ".audio"


class WildStringWorkerClient:
    """HTTP Pull client talking to WildString NAS endpoints with strict token isolation."""

    def __init__(
        self,
        server_url: str,
        token: str,
        worker_name: str,
        *,
        timeout: float = 60.0,
        download_timeout: float = 300.0,
        max_audio_bytes: int = MAX_AUDIO_BYTES,
        retry_max_attempts: int = 3,
        retry_sleep_fn: Callable[[float], None] | None = None,
        duration_probe: Callable[[Path], float] | None = None,
        resolve_public_dns: bool | None = None,
        client: Any = None,
        cdn_client: Any = None,
    ):
        self.server_url = server_url.rstrip("/")
        self.token = token
        self.worker_name = worker_name
        self.timeout = float(timeout)
        self.download_timeout = float(download_timeout)
        self.max_audio_bytes = int(max_audio_bytes)
        self.retry_max_attempts = max(1, int(retry_max_attempts))
        self._retry_sleep = retry_sleep_fn
        self._duration_probe = duration_probe
        self._resolve_public_dns = (
            (client is None and cdn_client is None)
            if resolve_public_dns is None
            else bool(resolve_public_dns)
        )

        self._owns_nas_client = client is None
        self._nas_client = (
            client
            if client is not None
            else httpx.Client(timeout=self.timeout, follow_redirects=False)
        )
        self._owns_cdn_client = cdn_client is None and client is None
        self._cdn_client = (
            cdn_client
            if cdn_client is not None
            else (
                client
                if client is not None
                else httpx.Client(timeout=self.download_timeout, follow_redirects=False)
            )
        )

    def _auth_headers(self, *, idempotency_key: str | None = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "X-WildString-Worker-Protocol": str(PROTOCOL_VERSION),
        }
        if idempotency_key:
            if not idempotency_key.isascii():
                idempotency_key = urllib.parse.quote(idempotency_key, safe=":")
            headers["Idempotency-Key"] = idempotency_key
        return headers

    def _retry_delay_sec(self, resp: Any | None, attempt: int) -> float:
        if resp is not None:
            raw = (resp.headers.get("Retry-After") or "").strip()
            if raw:
                try:
                    return max(0.0, min(30.0, float(raw)))
                except ValueError:
                    pass
        return min(30.0, float(2**attempt))

    def _post_with_retry(
        self,
        url: str,
        *,
        payload: dict[str, Any],
        timeout: float,
        idempotency_key: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        headers = self._auth_headers(idempotency_key=idempotency_key)
        sleep = self._retry_sleep or (cancel_event.wait if cancel_event else time.sleep)
        for attempt in range(self.retry_max_attempts):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Job cancelled before upload")
            try:
                resp = self._nas_client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=timeout,
                )
            except httpx.TransportError as exc:
                if attempt + 1 >= self.retry_max_attempts:
                    raise
                delay = self._retry_delay_sec(None, attempt)
                LOGGER.warning(
                    "Transient network error posting to %s (%s); retrying in %.1fs",
                    url,
                    exc,
                    delay,
                )
                sleep(delay)
                continue

            _check_worker_auth(resp)
            if resp.status_code in _RETRYABLE_HTTP_STATUS and attempt + 1 < self.retry_max_attempts:
                delay = self._retry_delay_sec(resp, attempt)
                LOGGER.warning(
                    "HTTP %s from %s; retrying in %.1fs",
                    resp.status_code,
                    url,
                    delay,
                )
                sleep(delay)
                continue
            return resp
        raise RuntimeError(f"Exhausted retries posting to {url}")

    def _api_url(self, path: str) -> str:
        return f"{self.server_url}{path}"

    def claim_job(
        self,
        capabilities: dict[str, Any],
        *,
        telemetry: dict[str, Any] | None = None,
        wait_sec: int = 0,
    ) -> ClaimedJob | None:
        if any(capabilities.get(k) for k in ("priority_only", "prefetch_only", "before_prefetch")):
            # Temporary claims must never advertise resident text capabilities.
            capabilities = capabilities.copy()
            for key in (
                *EBOOK_JOB_TYPES,
                "tts_model",
                "translation_model",
                "text_embed",
                "embedding_model",
                "embedding_dim",
            ):
                capabilities.pop(key, None)
            allowed = ASR_JOB_TYPES if capabilities.get("prefetch_only") else {"lyrics_align"}
            capabilities["job_types"] = [k for k in capabilities["job_types"] if k in allowed]
            if not capabilities["job_types"]:
                return None
        body: dict[str, Any] = {
            "worker_name": self.worker_name,
            "protocol_version": PROTOCOL_VERSION,
            "capabilities": capabilities,
        }
        if telemetry is not None:
            body["telemetry"] = telemetry
        bounded_wait = min(25, max(0, int(wait_sec)))
        if bounded_wait > 0:
            body["wait_sec"] = bounded_wait
        resp = self._nas_client.post(
            self._api_url("/api/v1/podcasts/transcription-jobs/claim"),
            json=body,
            headers=self._auth_headers(),
            timeout=max(self.timeout, float(bounded_wait) + 10.0),
        )
        if resp.status_code == 426:
            raise WorkerProtocolUpgradeError(
                f"Worker protocol v{PROTOCOL_VERSION} rejected (HTTP 426 Upgrade Required): {resp.text}"
            )
        if resp.status_code in (401, 403):
            raise WorkerAuthError(f"Worker authentication failed (HTTP {resp.status_code})")
        _check_worker_auth(resp)
        if resp.status_code == 204:
            return None
        if _is_invalid_worker_job_types(resp):
            raise WorkerUnsupportedJobTypesError(
                f"Server rejected job types with HTTP 422 invalid_worker_job_types: {resp.text}"
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"Claim failed with HTTP {resp.status_code}: {resp.text}")

        if not resp.content:
            return None
        data = resp.json()
        if not data:
            return None
        if "job" in data:
            if data["job"] is None:
                return None
            raw_job = data["job"]
        elif data.get("job_id") or data.get("id"):
            raw_job = data
        else:
            return None
        try:
            job = ClaimedJob.from_dict(raw_job)
            if job.job_type in EBOOK_JOB_TYPES:
                field = "tts_model" if job.job_type == "ebook_tts" else "translation_model"
                if getattr(job, field) != capabilities.get(field):
                    raise ValueError(f"Unexpected {field} for this worker")
            return job
        except ValueError as exc:
            job_id = raw_job.get("job_id") or raw_job.get("id")
            kind = raw_job.get("job_type")
            if kind not in TEXT_JOB_TYPES or not job_id:
                raise
            self.fail_job(str(job_id), str(exc), error_code=f"invalid_{kind}_job", retryable=False)
            return None

    def download_audio(self, job: ClaimedJob, dest_dir: Path) -> Path:
        return self.download_audio_with_metadata(job, dest_dir).path

    def download_audio_with_metadata(self, job: ClaimedJob, dest_dir: Path) -> DownloadResult:
        dest_dir.mkdir(parents=True, exist_ok=True)
        cdn_error: Exception | None = None
        nas_error: Exception | None = None

        if job.audio_fetch_mode != "nas_only" and job.source_audio_url:
            try:
                _validate_public_http_url(
                    job.source_audio_url, resolve_dns=self._resolve_public_dns
                )
                path, nbytes, sha256_hex, _ = self._download_stream(
                    url=job.source_audio_url,
                    dest_dir=dest_dir,
                    client=self._cdn_client,
                    headers={"User-Agent": "wildstring-transcribe-worker/0.1"},
                    stem="source_audio",
                    validate_public_redirects=True,
                )
                if job.audio_sha256 and sha256_hex != job.audio_sha256:
                    path.unlink(missing_ok=True)
                    raise WorkerJobError(
                        f"Direct RSS audio SHA-256 mismatch (expected {job.audio_sha256[:12]}, "
                        f"got {sha256_hex[:12]}; possible DAI or re-upload)",
                        error_code="audio_checksum_mismatch",
                        retryable=True,
                    )
                if (
                    job.audio_sha256 is None
                    and job.audio_duration_sec is not None
                    and job.nas_audio_url
                ):
                    probe = self._duration_probe or probe_duration
                    try:
                        actual_dur = probe(path)
                    except Exception as probe_exc:
                        LOGGER.debug("Skipping RSS duration drift check: %s", probe_exc)
                    else:
                        tolerance = max(5.0, float(job.audio_duration_sec) * 0.05)
                        if abs(actual_dur - float(job.audio_duration_sec)) > tolerance:
                            path.unlink(missing_ok=True)
                            raise WorkerJobError(
                                f"Direct RSS audio duration drift (expected {job.audio_duration_sec:.1f}s, "
                                f"got {actual_dur:.1f}s; possible DAI)",
                                error_code="audio_checksum_mismatch",
                                retryable=True,
                            )
                return DownloadResult(
                    path=path,
                    audio_source="rss_direct",
                    downloaded_bytes=nbytes,
                    sha256=sha256_hex,
                )
            except Exception as exc:
                cdn_error = exc
                LOGGER.warning(
                    "Direct CDN download unusable for job %s (%s); attempting NAS fallback",
                    job.job_id,
                    exc,
                )

        if job.nas_audio_url:
            try:
                result = self._download_nas_audio(job.nas_audio_url, dest_dir)
                if (
                    result.audio_source == "nas_original"
                    and job.audio_sha256
                    and result.sha256 != job.audio_sha256
                ):
                    result.path.unlink(missing_ok=True)
                    raise WorkerJobError(
                        f"NAS original audio SHA-256 mismatch (expected {job.audio_sha256[:12]}, "
                        f"got {result.sha256[:12]})",
                        error_code="audio_checksum_mismatch",
                        retryable=True,
                    )
                return result
            except (WorkerAuthError, WorkerProtocolUpgradeError, JobCancelledError):
                raise
            except Exception as exc:
                nas_error = exc

        if isinstance(nas_error, WorkerJobError):
            raise nas_error
        if isinstance(cdn_error, WorkerJobError) and nas_error is None:
            raise cdn_error
        raise WorkerJobError(
            f"Unable to download audio for job {job.job_id} "
            f"(cdn_error={cdn_error!r}, nas_error={nas_error!r})",
            error_code="audio_download_failed",
            retryable=True,
        )

    def _download_nas_audio(self, nas_audio_url: str, dest_dir: Path) -> DownloadResult:
        current_url = urllib.parse.urljoin(f"{self.server_url}/", nas_audio_url)
        _validate_http_url(current_url)
        if not _same_origin(current_url, self.server_url):
            raise RuntimeError(
                f"Refusing to send worker token to non-same-origin URL: {current_url}"
            )

        for _ in range(6):
            headers = (
                self._auth_headers()
                if _same_origin(current_url, self.server_url)
                else {"User-Agent": "wildstring-transcribe-worker/0.1"}
            )
            with self._nas_client.stream(
                "GET",
                current_url,
                headers=headers,
                timeout=self.download_timeout,
                follow_redirects=False,
            ) as resp:
                if 300 <= resp.status_code < 400 and resp.headers.get("Location"):
                    current_url = urllib.parse.urljoin(current_url, resp.headers["Location"])
                    _validate_http_url(current_url)
                    continue
                if resp.status_code == 426:
                    raise WorkerProtocolUpgradeError(
                        f"Worker protocol v{PROTOCOL_VERSION} rejected on audio download (HTTP 426)"
                    )
                if resp.status_code >= 400 and "Authorization" in headers:
                    resp.read()
                    _check_worker_auth(resp)
                    if resp.status_code in (401, 403, 409):
                        raise JobCancelledError(
                            f"NAS audio access revoked (HTTP {resp.status_code})"
                        )
                if resp.status_code >= 400:
                    raise RuntimeError(f"NAS audio download returned HTTP {resp.status_code}")
                path, nbytes, sha256_hex = self._write_response_to_file(
                    resp,
                    current_url,
                    dest_dir,
                    stem="nas_audio",
                )
                mode_hdr = (resp.headers.get("X-Wildstring-Audio-Mode") or "").strip().lower()
                if mode_hdr == "compact":
                    source_kind = "nas_compact"
                elif mode_hdr == "original":
                    source_kind = "nas_original"
                else:
                    query = urllib.parse.parse_qs(urllib.parse.urlsplit(current_url).query)
                    ct = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                    is_compact = query.get("compact") == ["1"] and ct in {
                        "audio/ogg",
                        "audio/opus",
                    }
                    source_kind = "nas_compact" if is_compact else "nas_original"
                return DownloadResult(
                    path=path,
                    audio_source=source_kind,
                    downloaded_bytes=nbytes,
                    sha256=sha256_hex,
                )

        raise RuntimeError("Too many redirects while downloading NAS audio")

    def _download_stream(
        self,
        *,
        url: str,
        dest_dir: Path,
        client: Any,
        headers: dict[str, str],
        stem: str,
        validate_public_redirects: bool = False,
    ) -> tuple[Path, int, str, str]:
        current_url = url
        for _ in range(6):
            if validate_public_redirects:
                _validate_public_http_url(current_url, resolve_dns=self._resolve_public_dns)
            else:
                _validate_http_url(current_url)
            with client.stream(
                "GET",
                current_url,
                headers=headers,
                timeout=self.download_timeout,
                follow_redirects=False,
            ) as resp:
                if 300 <= resp.status_code < 400 and resp.headers.get("Location"):
                    current_url = urllib.parse.urljoin(current_url, resp.headers["Location"])
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"Download from {current_url} failed with HTTP {resp.status_code}"
                    )
                final_url = str(resp.url or current_url)
                path, nbytes, sha256_hex = self._write_response_to_file(
                    resp, final_url, dest_dir, stem=stem
                )
                return path, nbytes, sha256_hex, final_url
        raise RuntimeError(f"Too many redirects while downloading {url}")

    def _write_response_to_file(
        self,
        resp: Any,
        final_url: str,
        dest_dir: Path,
        *,
        stem: str,
    ) -> tuple[Path, int, str]:
        content_length = resp.headers.get("Content-Length")
        if (
            content_length
            and content_length.isdigit()
            and int(content_length) > self.max_audio_bytes
        ):
            raise RuntimeError(
                f"Remote audio exceeds max_audio_bytes ({content_length} > {self.max_audio_bytes})"
            )

        ext = _guess_extension(final_url, resp.headers.get("Content-Type"))
        dest_path = dest_dir / f"{stem}{ext}"
        part_path = dest_dir / f"{stem}{ext}.part"
        total_bytes = 0
        digest = hashlib.sha256()
        try:
            with part_path.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    if chunk:
                        total_bytes += len(chunk)
                        if total_bytes > self.max_audio_bytes:
                            raise RuntimeError(
                                f"Downloaded audio exceeded max_audio_bytes ({self.max_audio_bytes})"
                            )
                        digest.update(chunk)
                        fh.write(chunk)
            if total_bytes <= 0:
                raise RuntimeError(f"Downloaded empty audio response from {final_url}")
            part_path.replace(dest_path)
            return dest_path, total_bytes, digest.hexdigest()
        except Exception:
            part_path.unlink(missing_ok=True)
            raise

    def report_progress(
        self,
        job_id: str,
        *,
        stage: str,
        chunk: int,
        total_chunks: int,
        elapsed_sec: float,
        telemetry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "worker_name": self.worker_name,
            "stage": stage,
            "chunk": int(chunk),
            "total_chunks": int(total_chunks),
            "elapsed_sec": round(float(elapsed_sec), 2),
        }
        if telemetry is not None:
            body["telemetry"] = telemetry
        try:
            resp = self._nas_client.post(
                self._api_url(f"/api/v1/podcasts/transcription-jobs/{job_id}/progress"),
                json=body,
                headers=self._auth_headers(),
                timeout=self.timeout,
            )
            if resp.status_code == 426:
                raise WorkerProtocolUpgradeError(
                    f"Worker protocol v{PROTOCOL_VERSION} rejected on progress (HTTP 426): {resp.text}"
                )
            _check_worker_auth(resp)
            if resp.status_code in (401, 403, 409):
                raise JobCancelledError(
                    f"Job {job_id} lease lost or cancelled (HTTP {resp.status_code})"
                )
            if resp.status_code >= 400:
                LOGGER.warning(
                    "Progress update for job %s returned HTTP %s: %s",
                    job_id,
                    resp.status_code,
                    resp.text,
                )
                return {}
            if resp.content:
                try:
                    body = resp.json()
                except ValueError:
                    body = None
                if isinstance(body, dict):
                    if body.get("cancelled") is True:
                        raise JobCancelledError(f"Job {job_id} cancelled by server")
                    return body
            return {}
        except (WorkerAuthError, WorkerProtocolUpgradeError, JobCancelledError):
            raise
        except Exception as exc:
            LOGGER.warning("Transient error reporting progress for job %s: %s", job_id, exc)
            return {}

    def complete_job(
        self,
        job_id: str,
        payload: CompletePayload | TextEmbedPayload | EbookPayload,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        resp = self._post_with_retry(
            self._api_url(f"/api/v1/podcasts/transcription-jobs/{job_id}/complete"),
            payload=payload.to_worker_dict(),
            timeout=max(self.timeout, 120.0),
            idempotency_key=f"{job_id}:complete:{self.worker_name}",
            cancel_event=cancel_event,
        )
        if resp.status_code == 426:
            raise WorkerProtocolUpgradeError(
                f"Worker protocol v{PROTOCOL_VERSION} rejected on complete (HTTP 426): {resp.text}"
            )
        if resp.status_code in (401, 403, 409):
            raise JobCancelledError(
                f"Complete rejected because job {job_id} lease was lost or cancelled (HTTP {resp.status_code})"
            )
        if resp.status_code >= 400:
            if isinstance(payload, EbookPayload):
                raise WorkerJobError(
                    f"Ebook upload rejected (HTTP {resp.status_code})",
                    error_code="upload_failed",
                    retryable=resp.status_code in _RETRYABLE_HTTP_STATUS,
                )
            raise RuntimeError(f"Complete call failed with HTTP {resp.status_code}: {resp.text}")
        if not resp.content:
            return {}
        return resp.json()

    def fail_job(
        self,
        job_id: str,
        error: str,
        *,
        error_code: str = "worker_internal_error",
        retryable: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> None:
        try:
            resp = self._post_with_retry(
                self._api_url(f"/api/v1/podcasts/transcription-jobs/{job_id}/fail"),
                payload={
                    "worker_name": self.worker_name,
                    "error_code": str(error_code),
                    "error": str(error)[:2000],
                    "retryable": bool(retryable),
                },
                timeout=self.timeout,
                idempotency_key=f"{job_id}:fail:{self.worker_name}",
                cancel_event=cancel_event,
            )
            if resp.status_code == 426:
                raise WorkerProtocolUpgradeError(
                    f"Worker protocol v{PROTOCOL_VERSION} rejected on fail (HTTP 426): {resp.text}"
                )
            if resp.status_code in (401, 403, 409) or (
                resp.status_code == 200 and resp.content and resp.json().get("cancelled") is True
            ):
                if cancel_event is not None:
                    cancel_event.set()
                return
            if resp.status_code >= 400:
                LOGGER.warning(
                    "Fail report for job %s returned HTTP %s: %s",
                    job_id,
                    resp.status_code,
                    resp.text,
                )
        except JobCancelledError:
            # The heartbeat already signalled cancellation during retry backoff.
            return
        except (WorkerAuthError, WorkerProtocolUpgradeError):
            raise
        except Exception as exc:
            LOGGER.warning("Failed to report error for job %s: %s", job_id, exc)

    def close(self) -> None:
        if self._owns_nas_client and self._nas_client is not None:
            self._nas_client.close()
            self._nas_client = None
        if self._owns_cdn_client and self._cdn_client is not None:
            self._cdn_client.close()
            self._cdn_client = None


class _LeaseHeartbeat:
    """Background lease-renewal thread emitting periodic progress heartbeats."""

    def __init__(
        self,
        client: WildStringWorkerClient,
        job_id: str,
        interval_sec: float,
        cancel_event: threading.Event,
        *,
        priority_pending_event: threading.Event | None = None,
        telemetry_provider: Callable[[], dict[str, Any] | None] | None = None,
    ):
        self._client = client
        self._job_id = job_id
        self._interval = max(1.0, float(interval_sec))
        self._cancel_event = cancel_event
        self._priority_pending_event = priority_pending_event
        self._telemetry_provider = telemetry_provider
        self._lock = threading.Lock()
        self._stage = "downloading"
        self._chunk = 0
        self._total_chunks = 0
        self._started = time.monotonic()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.fatal_error: Exception | None = None

    def update(self, stage: str, chunk: int, total_chunks: int) -> None:
        with self._lock:
            self._stage = stage
            self._chunk = chunk
            self._total_chunks = total_chunks

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run,
            name=f"lease-heartbeat-{self._job_id}",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            with self._lock:
                stage = self._stage
                chunk = self._chunk
                total_chunks = self._total_chunks
            try:
                resp = self._client.report_progress(
                    self._job_id,
                    stage=stage,
                    chunk=chunk,
                    total_chunks=total_chunks,
                    elapsed_sec=time.monotonic() - self._started,
                    telemetry=(
                        self._telemetry_provider() if self._telemetry_provider is not None else None
                    ),
                )
                if (
                    self._priority_pending_event is not None
                    and isinstance(resp, dict)
                    and resp.get("priority_pending") is True
                ):
                    self._priority_pending_event.set()
            except JobCancelledError:
                self._cancel_event.set()
                self._stop.set()
                return
            except (WorkerAuthError, WorkerProtocolUpgradeError) as exc:
                self.fatal_error = exc
                self._cancel_event.set()
                self._stop.set()
                return

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


@dataclass(slots=True)
class _PrefetchedJob:
    """Single bounded prefetched background transcription job with live lease heartbeat."""

    job: ClaimedJob
    temp_dir: Path
    heartbeat: _LeaseHeartbeat
    cancel_event: threading.Event
    download: DownloadResult
    wav16k_path: Path | None
    duration_sec: float | None
    download_sec: float
    preprocess_sec: float

    def cleanup(self) -> None:
        self.heartbeat.stop()
        shutil.rmtree(self.temp_dir, ignore_errors=True)


class _BoundedPrefetcher:
    """1-slot background prefetcher for podcast and audiobook jobs (claims via prefetch_only=True)."""

    def __init__(
        self,
        config: WorkerConfig,
        client: WildStringWorkerClient,
        capabilities: dict[str, Any],
        *,
        telemetry_provider: Callable[[], dict[str, Any] | None] | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._telemetry_provider = telemetry_provider
        self._lock = threading.Lock()
        self.update_capabilities(capabilities)
        self._enabled = True
        self._ready: _PrefetchedJob | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.fatal_error: Exception | None = None

    def set_enabled(self, enabled: bool) -> None:
        """Toggle future prefetch claims without dropping any already-claimed lease."""
        with self._lock:
            self._enabled = bool(enabled)

    def update_capabilities(self, capabilities: dict[str, Any]) -> None:
        with self._lock:
            self._prefetch_caps = {
                **capabilities,
                "prefetch_only": True,
                "job_types": [kind for kind in capabilities["job_types"] if kind in ASR_JOB_TYPES],
            }

    def trigger(self) -> None:
        with self._lock:
            if not self._enabled or self._stop.is_set() or self._ready is not None:
                return
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._run_once,
                name="worker-prefetch-1slot",
                daemon=True,
            )
            self._thread.start()

    def _run_once(self) -> None:
        with self._lock:
            if not self._enabled or self._stop.is_set():
                return
            caps = dict(self._prefetch_caps)
        try:
            job = self._client.claim_job(
                caps,
                telemetry=(
                    self._telemetry_provider() if self._telemetry_provider is not None else None
                ),
            )
        except (WorkerAuthError, WorkerProtocolUpgradeError) as exc:
            self.fatal_error = exc
            return
        except Exception as exc:
            LOGGER.debug("Prefetch claim skipped due to transient error: %s", exc)
            return
        if job is None or self._stop.is_set():
            return

        interval = self._config.lease_heartbeat_sec
        if job.lease_sec > 0:
            interval = min(interval, max(5.0, job.lease_sec / 3.0))
        cancel_event = threading.Event()
        hb = _LeaseHeartbeat(
            self._client,
            job.job_id,
            interval_sec=interval,
            cancel_event=cancel_event,
            telemetry_provider=self._telemetry_provider,
        )
        hb.start()
        temp_dir = Path(tempfile.mkdtemp(prefix=f"wildstring-prefetch-{job.job_id}-"))
        try:
            t_dl = time.monotonic()
            download = self._client.download_audio_with_metadata(job, temp_dir)
            dl_sec = time.monotonic() - t_dl
            if cancel_event.is_set() or self._stop.is_set():
                hb.stop()
                shutil.rmtree(temp_dir, ignore_errors=True)
                return
            hb.update("chunking", 0, 0)
            t_prep = time.monotonic()
            work_dir = temp_dir / "work"
            work_dir.mkdir(parents=True, exist_ok=True)
            wav16k, dur_sec = normalize_to_wav16k(download.path, work_dir / "audio_16k.wav")
            prep_sec = time.monotonic() - t_prep
            if cancel_event.is_set() or self._stop.is_set():
                hb.stop()
                shutil.rmtree(temp_dir, ignore_errors=True)
                return
            prefetched = _PrefetchedJob(
                job=job,
                temp_dir=temp_dir,
                heartbeat=hb,
                cancel_event=cancel_event,
                download=download,
                wav16k_path=wav16k,
                duration_sec=dur_sec,
                download_sec=dl_sec,
                preprocess_sec=prep_sec,
            )
            with self._lock:
                if self._stop.is_set() or self._ready is not None:
                    prefetched.cleanup()
                else:
                    self._ready = prefetched
                    LOGGER.info(
                        "Prefetched transcription job %s (%.1fs audio ready in %.1fs)",
                        job.job_id,
                        dur_sec,
                        dl_sec + prep_sec,
                    )
        except JobCancelledError:
            hb.stop()
            shutil.rmtree(temp_dir, ignore_errors=True)
        except (WorkerAuthError, WorkerProtocolUpgradeError) as exc:
            self.fatal_error = exc
            hb.stop()
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception as exc:
            error_code, retryable = _classify_job_error(exc)
            try:
                self._client.fail_job(
                    job.job_id, str(exc), error_code=error_code, retryable=retryable
                )
            except (WorkerAuthError, WorkerProtocolUpgradeError) as up_exc:
                self.fatal_error = up_exc
            hb.stop()
            shutil.rmtree(temp_dir, ignore_errors=True)

    def has_ready(self) -> bool:
        with self._lock:
            return self._ready is not None

    def pop_ready(self) -> _PrefetchedJob | None:
        with self._lock:
            item = self._ready
            self._ready = None
        if item is not None and item.cancel_event.is_set():
            item.cleanup()
            return None
        return item

    def shutdown(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            item = self._ready
            self._ready = None
        if item is not None:
            item.cleanup()


def process_claimed_job(
    job: ClaimedJob,
    config: WorkerConfig,
    client: WildStringWorkerClient,
    transcriber: TranscriptionEngine | ChunkTranscriber | None,
    runtime: WorkerRuntime,
    voiceprint_extractor: VoiceprintBackend | None = None,
    *,
    status_tracker: WorkerStatusTracker | None = None,
    lyrics_separator: VocalSeparator | None = None,
    lyrics_aligner: LyricsAlignerBackend | None = None,
    text_embedder: TextEmbedder | None = None,
    ebook_tts: EbookTtsBackend | None = None,
    ebook_translator: EbookTranslatorBackend | None = None,
    vocal_cache: VocalStemCache | None = None,
    capabilities: dict[str, Any] | None = None,
    allow_after_chunk: bool = False,
    prefetched: _PrefetchedJob | None = None,
    on_start_prefetch: Callable[[], None] | None = None,
    telemetry_provider: Callable[[], dict[str, Any] | None] | None = None,
    effective_chunk_target_sec: float | None = None,
    outcome_sink: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a leased job and submit its result while the heartbeat is active."""
    interval = config.lease_heartbeat_sec
    if job.lease_sec > 0:
        interval = min(interval, max(5.0, job.lease_sec / 3.0))

    priority_pending_event = threading.Event()
    if prefetched is not None:
        cancel_event = prefetched.cancel_event
        heartbeat = prefetched.heartbeat
        heartbeat._priority_pending_event = priority_pending_event
        heartbeat._telemetry_provider = telemetry_provider
        temp_dir = prefetched.temp_dir
    else:
        cancel_event = threading.Event()
        heartbeat = _LeaseHeartbeat(
            client,
            job.job_id,
            interval_sec=interval,
            cancel_event=cancel_event,
            priority_pending_event=priority_pending_event,
            telemetry_provider=telemetry_provider,
        )
        heartbeat.start()
        temp_dir = None

    def check_lease() -> None:
        if heartbeat.fatal_error is not None:
            raise heartbeat.fatal_error
        if cancel_event.is_set():
            raise JobCancelledError(f"Job {job.job_id} lease lost or cancelled")

    try:
        if job.job_type == "voiceprint_only":
            if voiceprint_extractor is None:
                raise WorkerJobError(
                    f"Job {job.job_id} requires a voiceprint backend, but none is configured",
                    error_code="missing_voiceprint_backend",
                    retryable=False,
                )
            if not job.input_segments:
                raise WorkerJobError(
                    f"Voiceprint-only job {job.job_id} missing input_segments",
                    error_code="missing_input_segments",
                    retryable=False,
                )
        elif job.job_type == "transcribe":
            if transcriber is None:
                raise WorkerJobError(
                    f"Job {job.job_id} requires a transcription engine, but worker is voiceprint-only",
                    error_code="unsupported_job_type",
                    retryable=False,
                )
        elif job.job_type == "lyrics_align":
            if lyrics_aligner is None:
                raise WorkerJobError(
                    f"Job {job.job_id} requires a lyrics aligner backend, but none is configured",
                    error_code="unsupported_job_type",
                    retryable=False,
                )
            if not job.lyrics_text:
                raise WorkerJobError(
                    f"Lyrics alignment job {job.job_id} missing lyrics_text",
                    error_code="missing_lyrics_text",
                    retryable=False,
                )
        elif job.job_type not in TEXT_JOB_TYPES:
            raise WorkerJobError(
                f"Unsupported job_type: {job.job_type!r}",
                error_code="unsupported_job_type",
                retryable=False,
            )

        LOGGER.info(
            "Claimed job %s (type=%s, target=%s, fetch_mode=%s, duration=%s, prefetched=%s)",
            job.job_id,
            job.job_type,
            job.track_id or job.episode_id or "-",
            job.audio_fetch_mode,
            f"{job.audio_duration_sec:.0f}s" if job.audio_duration_sec else "unknown",
            prefetched is not None,
        )
        if status_tracker is not None:
            status_tracker.mark_job_claimed(
                job_id=job.job_id,
                episode_id=job.track_id or job.episode_id or None,
                job_type=job.job_type,
                fetch_mode=job.audio_fetch_mode,
                audio_duration_sec=job.audio_duration_sec,
            )

        def on_progress(stage: str, chunk: int, total_chunks: int, elapsed_sec: float) -> None:
            heartbeat.update(stage, chunk, total_chunks)
            if status_tracker is not None:
                status_tracker.mark_job_progress(
                    stage=stage,
                    chunk=chunk,
                    total_chunks=total_chunks,
                )
            try:
                resp = client.report_progress(
                    job.job_id,
                    stage=stage,
                    chunk=chunk,
                    total_chunks=total_chunks,
                    elapsed_sec=elapsed_sec,
                    telemetry=(telemetry_provider() if telemetry_provider is not None else None),
                )
                if isinstance(resp, dict) and resp.get("priority_pending") is True:
                    priority_pending_event.set()
            except JobCancelledError:
                cancel_event.set()
                raise
            if (
                on_start_prefetch is not None
                and stage == "transcribing"
                and (total_chunks <= 2 or chunk >= max(1, total_chunks - 2))
            ):
                on_start_prefetch()

        text_payload: TextEmbedPayload | EbookPayload | None = None
        if job.job_type in EBOOK_JOB_TYPES:
            narrating = job.job_type == "ebook_tts"
            backend = ebook_tts if narrating else ebook_translator
            if backend is None:
                raise WorkerJobError(
                    "Ebook backend unavailable", error_code="unsupported_job_type", retryable=False
                )
            started = time.monotonic()
            on_progress("synthesizing" if narrating else "translating", 0, 1, 0.0)
            check_lease()
            reset_peak_vram(runtime.device)
            if hasattr(backend, "cancel_event"):
                backend.cancel_event = cancel_event
            fields: dict[str, str | int]
            if narrating:
                audio = backend.synthesize(job.text, job.voice_id)
                fields = {
                    "tts_model": job.tts_model,
                    "format": audio.format,
                    "duration_ms": audio.duration_ms,
                    "audio_base64": base64.b64encode(audio.audio).decode("ascii"),
                }
            else:
                fields = {
                    "translation_model": job.translation_model,
                    "translation": backend.translate(job.text, job.target_lang),
                }
            text_payload = EbookPayload(
                job.job_type,
                config.worker_name,
                fields,
                time.monotonic() - started,
                get_peak_vram_mib(runtime.device),
            )
        elif job.job_type == "text_embed":
            if text_embedder is None:
                raise WorkerJobError(
                    "No text embedding model configured",
                    error_code="unsupported_job_type",
                    retryable=False,
                )
            started = time.monotonic()
            reset_peak_vram(runtime.device)
            size = config.embed_batch_size
            total = (len(job.items) + size - 1) // size
            vectors = []
            on_progress("embedding", 0, total, 0.0)
            for offset in range(0, len(job.items), size):
                check_lease()
                batch = job.items[offset : offset + size]
                embeddings = text_embedder.encode(batch)
                vectors.extend(
                    {"id": item.id, "embedding": row.tolist()}
                    for item, row in zip(batch, embeddings, strict=True)
                )
                check_lease()
                on_progress("embedding", offset // size + 1, total, time.monotonic() - started)

            text_payload = TextEmbedPayload(
                worker_name=config.worker_name,
                embedding_model=text_embedder.model_id,
                embedding_dim=text_embedder.embedding_dim,
                vectors=vectors,
                elapsed_sec=time.monotonic() - started,
                peak_vram_mib=get_peak_vram_mib(runtime.device),
            )

        if text_payload is not None:
            check_lease()
            result = client.complete_job(job.job_id, text_payload, cancel_event=cancel_event)
            wall_sec = time.monotonic() - started
            if outcome_sink is not None:
                outcome_sink.update(wall_sec=wall_sec, peak_vram_mib=text_payload.peak_vram_mib)
            if status_tracker is not None:
                status_tracker.mark_job_finished(status="completed", elapsed_sec=wall_sec)
            LOGGER.info("Completed %s job %s (%.2fs)", job.job_type, job.job_id, wall_sec)
            return result

        if prefetched is not None:
            download = prefetched.download
            dl_sec = prefetched.download_sec
            pre_wav = prefetched.wav16k_path
            pre_dur = prefetched.duration_sec
            initial_stages: dict[str, float] = {
                "download": round(dl_sec, 3),
                "preprocess": round(prefetched.preprocess_sec, 3),
            }
        else:
            temp_dir = Path(tempfile.mkdtemp(prefix=f"wildstring-job-{job.job_id}-"))
            dl_started = time.monotonic()
            download = client.download_audio_with_metadata(job, temp_dir)
            dl_sec = time.monotonic() - dl_started
            pre_wav = None
            pre_dur = None
            initial_stages = {"download": round(dl_sec, 3)}

        if status_tracker is not None:
            status_tracker.mark_job_downloaded(
                audio_source=download.audio_source,
                downloaded_bytes=download.downloaded_bytes,
            )
        LOGGER.info(
            "Audio ready for job %s via %s (%.2f MiB in %.1fs)",
            job.job_id,
            download.audio_source,
            download.downloaded_bytes / (1024 * 1024),
            dl_sec,
        )
        reported_sha256 = download.sha256 if download.audio_source != "nas_compact" else None

        def on_chunk_boundary(done_idx: int, total_chunks: int) -> None:
            if (
                not allow_after_chunk
                or not priority_pending_event.is_set()
                or cancel_event.is_set()
                or lyrics_aligner is None
                or capabilities is None
            ):
                return
            priority_pending_event.clear()
            LOGGER.info(
                "Priority lyrics pending at chunk boundary %d/%d; checking queue while keeping job %s lease alive",
                done_idx,
                total_chunks,
                job.job_id,
            )
            priority_caps = {
                **capabilities,
                "priority_only": True,
                "job_types": ["lyrics_align"],
            }
            try:
                priority_job = client.claim_job(
                    priority_caps,
                    telemetry=(telemetry_provider() if telemetry_provider is not None else None),
                )
            except (WorkerAuthError, WorkerProtocolUpgradeError):
                raise
            except Exception as exc:
                LOGGER.warning(
                    "Transient error during priority claim at chunk %d/%d; resuming podcast job %s: %s",
                    done_idx,
                    total_chunks,
                    job.job_id,
                    exc,
                )
                return
            if priority_job is None:
                LOGGER.info("Priority claim returned 204; resuming podcast job %s", job.job_id)
                return
            if priority_job.job_type != "lyrics_align":
                LOGGER.warning(
                    "Priority claim returned unexpected job_type=%s; releasing and resuming podcast job %s",
                    priority_job.job_type,
                    job.job_id,
                )
                client.fail_job(
                    priority_job.job_id,
                    f"Unexpected job_type={priority_job.job_type!r} for priority_only lyrics claim",
                    error_code="unsupported_job_type",
                    retryable=True,
                )
                return

            # Release transcription model VRAM before running Demucs + CTC alignment.
            if transcriber is not None:
                transcriber.unload()
            try:
                process_claimed_job(
                    priority_job,
                    config,
                    client,
                    None,
                    runtime,
                    voiceprint_extractor=None,
                    status_tracker=status_tracker,
                    lyrics_separator=lyrics_separator,
                    lyrics_aligner=lyrics_aligner,
                    vocal_cache=vocal_cache,
                    capabilities=capabilities,
                    allow_after_chunk=False,
                    telemetry_provider=telemetry_provider,
                )
            except (WorkerAuthError, WorkerProtocolUpgradeError):
                raise
            except JobCancelledError as exc:
                LOGGER.info("Priority job %s cancelled: %s", priority_job.job_id, exc)
            except Exception as exc:
                LOGGER.warning(
                    "Priority job %s failed during preemption: %s", priority_job.job_id, exc
                )
            finally:
                if lyrics_separator is not None:
                    lyrics_separator.unload()
                lyrics_aligner.unload()
                if status_tracker is not None:
                    status_tracker.mark_job_claimed(
                        job_id=job.job_id,
                        episode_id=job.episode_id,
                        job_type=job.job_type,
                        fetch_mode=job.audio_fetch_mode,
                        audio_duration_sec=job.audio_duration_sec,
                    )
                    status_tracker.mark_job_progress(
                        stage="transcribing",
                        chunk=done_idx,
                        total_chunks=total_chunks,
                    )

            if heartbeat.fatal_error is not None:
                raise heartbeat.fatal_error
            if cancel_event.is_set():
                raise JobCancelledError(
                    f"Podcast job {job.job_id} lease lost or cancelled during priority preemption"
                )
            LOGGER.info(
                "Resuming podcast job %s from chunk %d/%d after priority lyrics job %s",
                job.job_id,
                done_idx + 1,
                total_chunks,
                priority_job.job_id,
            )

        if job.job_type == "voiceprint_only":
            if voiceprint_extractor is None:
                raise WorkerJobError(
                    f"Job {job.job_id} requires a voiceprint backend, but none is configured",
                    error_code="missing_voiceprint_backend",
                    retryable=False,
                )
            payload = run_voiceprint_pipeline(
                download.path,
                job.input_segments,
                voiceprint_extractor,
                runtime,
                hotwords=job.hotwords,
                work_dir=temp_dir / "work",
                resolve_speakers_locally=False,
                worker_name=config.worker_name,
                progress_callback=on_progress,
                cancel_event=cancel_event,
                audio_source=download.audio_source,
                downloaded_bytes=download.downloaded_bytes,
                audio_sha256=reported_sha256,
                expected_duration_sec=job.audio_duration_sec,
            )
            payload.metrics.stage_seconds["download"] = round(dl_sec, 3)
        elif job.job_type == "lyrics_align":
            if lyrics_aligner is None or not job.lyrics_text:
                raise WorkerJobError(
                    f"Job {job.job_id} cannot execute lyrics_align without aligner and lyrics_text",
                    error_code="unsupported_job_type",
                    retryable=False,
                )
            try:
                lyrics_res = run_lyrics_alignment_pipeline(
                    download.path,
                    job.lyrics_text,
                    runtime,
                    separator=lyrics_separator,
                    aligner=lyrics_aligner,
                    title=job.track_title,
                    artists=job.track_artists,
                    language=job.language,
                    bilingual_interleaved=job.lyrics_bilingual_interleaved,
                    line_ids=job.lyrics_line_ids or None,
                    lyrics_mode=job.lyrics_mode,
                    lead_ms=job.lyrics_lead_ms,
                    work_dir=temp_dir / "work",
                    progress_callback=on_progress,
                    cancel_event=cancel_event,
                    audio_source=download.audio_source,
                    downloaded_bytes=download.downloaded_bytes,
                    audio_sha256=download.sha256,
                    vocal_cache=vocal_cache,
                    initial_stage_seconds=initial_stages,
                )
            except ValueError as exc:
                raise WorkerJobError(
                    str(exc),
                    error_code="invalid_lyrics_line_ids",
                    retryable=False,
                ) from exc
            elapsed_total = max(1e-6, lyrics_res.metrics.elapsed_sec + dl_sec)
            payload = CompletePayload(
                protocol_version=PROTOCOL_VERSION,
                job_type="lyrics_align",
                transcription_model=lyrics_res.metrics.aligner_model,
                embedding_model=None,
                segments=[],
                cluster_embeddings={},
                cue_seeds=[],
                metrics=PipelineMetrics(
                    audio_duration_sec=lyrics_res.metrics.audio_duration_sec,
                    total_chunks=1,
                    elapsed_sec=elapsed_total,
                    realtime_factor=round(lyrics_res.metrics.audio_duration_sec / elapsed_total, 2),
                    backend=f"lyrics-align:{lyrics_res.metrics.aligner}",
                    device=runtime.device,
                    dtype=runtime.dtype,
                    transcription_model=lyrics_res.metrics.aligner_model,
                    embedding_model=None,
                    peak_vram_mib=lyrics_res.metrics.peak_vram_mib,
                    audio_source=download.audio_source,
                    downloaded_bytes=download.downloaded_bytes,
                    audio_sha256=reported_sha256,
                    stage_seconds=dict(lyrics_res.metrics.stage_seconds),
                ),
                worker_name=config.worker_name,
                lyrics_result=lyrics_res.to_protocol_dict(),
            )
        else:
            if transcriber is None:
                raise WorkerJobError(
                    f"Job {job.job_id} requires a transcription engine, but worker is voiceprint-only",
                    error_code="unsupported_job_type",
                    retryable=False,
                )
            effective_vp = voiceprint_extractor if job.extract_voiceprints else None
            payload = run_transcription_pipeline(
                download.path,
                transcriber,
                runtime,
                voiceprint_extractor=effective_vp,
                hotwords=job.hotwords,
                prompt=job.prompt,
                chunk_target_sec=(
                    job.chunk_target_sec or effective_chunk_target_sec or config.chunk_target_sec
                ),
                overlap_sec=config.overlap_sec,
                work_dir=temp_dir / "work",
                resolve_speakers_locally=False,
                worker_name=config.worker_name,
                progress_callback=on_progress,
                cancel_event=cancel_event,
                audio_source=download.audio_source,
                downloaded_bytes=download.downloaded_bytes,
                audio_sha256=reported_sha256,
                expected_duration_sec=job.audio_duration_sec,
                language=job.language,
                extra_options=job.extra_options,
                job_id=job.job_id,
                checkpoint_path=temp_dir / "work" / "checkpoint.json",
                max_chunk_retries=config.max_chunk_retries,
                on_chunk_boundary=on_chunk_boundary if allow_after_chunk else None,
                pre_normalized_wav16k=pre_wav,
                pre_normalized_duration_sec=pre_dur,
                initial_stage_seconds=initial_stages,
            )

        check_lease()
        upload_started = time.monotonic()
        result = client.complete_job(job.job_id, payload)
        upload_sec = time.monotonic() - upload_started
        payload.metrics.stage_seconds["upload"] = round(upload_sec, 3)
        if outcome_sink is not None:
            outcome_sink.update(
                {
                    "audio_duration_sec": payload.metrics.audio_duration_sec,
                    "wall_sec": payload.metrics.elapsed_sec + upload_sec,
                    "download_sec": dl_sec,
                    "peak_vram_mib": payload.metrics.peak_vram_mib,
                }
            )

        if status_tracker is not None:
            status_tracker.mark_job_finished(
                status="completed",
                segments=len(payload.segments),
                clusters=len(payload.cluster_embeddings),
                cue_seeds=len(payload.cue_seeds),
                elapsed_sec=payload.metrics.elapsed_sec + upload_sec,
                rtf=payload.metrics.realtime_factor,
                audio_source=download.audio_source,
            )
        LOGGER.info(
            "Completed job %s (type=%s): segments=%d, clusters=%d, cue_seeds=%d, elapsed=%.1fs, upload=%.2fs, rtf=%.2fx",
            job.job_id,
            job.job_type,
            len(payload.segments),
            len(payload.cluster_embeddings),
            len(payload.cue_seeds),
            payload.metrics.elapsed_sec,
            upload_sec,
            payload.metrics.realtime_factor,
        )
        return result
    except JobCancelledError as exc:
        if heartbeat.fatal_error is not None:
            raise heartbeat.fatal_error from None
        if status_tracker is not None:
            status_tracker.mark_job_finished(status="cancelled", error=str(exc))
        raise
    except (WorkerAuthError, WorkerProtocolUpgradeError) as exc:
        if status_tracker is not None:
            status_tracker.mark_job_finished(status="auth_error", error=str(exc))
        raise
    except Exception as exc:
        error_code, retryable = _classify_job_error(exc)
        # Model exceptions can contain the reader's paragraph or translation.
        private = job.job_type in EBOOK_JOB_TYPES
        detail = error_code if private else str(exc)
        client.fail_job(
            job.job_id,
            detail,
            error_code=error_code,
            retryable=retryable,
            cancel_event=cancel_event,
        )
        if cancel_event.is_set():
            if status_tracker is not None:
                status_tracker.mark_job_finished(status="cancelled")
            check_lease()
        if status_tracker is not None:
            status_tracker.mark_job_finished(
                status="failed", error=detail if private else f"{error_code}: {detail}"
            )
        if private:
            raise WorkerJobError(detail, error_code=error_code, retryable=retryable) from None
        raise
    finally:
        heartbeat.stop()
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


def run_worker_loop(
    config: WorkerConfig,
    client: WildStringWorkerClient,
    transcriber: TranscriptionEngine | ChunkTranscriber | None,
    runtime: WorkerRuntime,
    voiceprint_extractor: VoiceprintBackend | None = None,
    *,
    lyrics_separator: VocalSeparator | None = None,
    lyrics_aligner: LyricsAlignerBackend | None = None,
    text_embedder: TextEmbedder | None = None,
    ebook_tts: EbookTtsBackend | None = None,
    ebook_translator: EbookTranslatorBackend | None = None,
    stop_event: threading.Event | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> int:
    """Run the stateless HTTP pull worker loop until once=True or shutdown signal."""
    stop = stop_event or threading.Event()
    prev_sigint = None
    prev_sigterm = None
    engine = ensure_transcription_engine(transcriber) if transcriber is not None else None

    backends = {
        "transcribe": engine,
        "audiobook": engine,
        "voiceprint_only": voiceprint_extractor,
        "lyrics_align": lyrics_aligner,
        "text_embed": text_embedder,
        "ebook_tts": ebook_tts,
        "ebook_translate": ebook_translator,
    }
    effective_job_types = [
        jt for jt in dict.fromkeys(config.job_types) if backends.get(jt) is not None
    ]
    if not effective_job_types:
        raise ValueError("Worker has no runnable job types (configure a matching backend)")

    if threading.current_thread() is threading.main_thread():

        def _handle_signal(_signum: int, _frame: Any) -> None:
            stop.set()

        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

    can_after_chunk = bool(
        config.enable_after_chunk
        and "transcribe" in effective_job_types
        and "lyrics_align" in effective_job_types
        and engine is not None
        and lyrics_aligner is not None
    )

    tuning_store = (
        TuningProfileStore(config.tuning_profile_path)
        if config.tuning_profile_path is not None
        else None
    )
    if config.telemetry_enabled:
        warm_gpu_telemetry(runtime.device)

    def _gpu_identity_ready(gpu: dict[str, Any] | None) -> bool:
        if not runtime.device.startswith("cuda"):
            return True
        return bool(
            isinstance(gpu, dict)
            and isinstance(gpu.get("name"), str)
            and gpu["name"].strip()
            and isinstance(gpu.get("total_mib"), int)
            and gpu["total_mib"] > 0
        )

    def _compute_fp_key(gpu: dict[str, Any] | None) -> str | None:
        if not _gpu_identity_ready(gpu):
            return None
        hw_fp = HardwareFingerprint(
            device=runtime.device,
            gpu_name=str(gpu["name"]) if (gpu and gpu.get("name")) else None,
            gpu_total_mib=(
                int(gpu["total_mib"]) if (gpu and isinstance(gpu.get("total_mib"), int)) else None
            ),
            engine_id=engine.engine_id if engine is not None else None,
            model_name=engine.model_name if engine is not None else None,
            dtype=runtime.dtype,
        )
        return hw_fp.digest()

    vocal_cache = (
        VocalStemCache(cache_dir=config.vocal_cache_dir)
        if (
            config.vocal_cache_enabled
            and "lyrics_align" in effective_job_types
            and lyrics_aligner is not None
        )
        else None
    )
    prefetch_capable = not config.once and not ASR_JOB_TYPES.isdisjoint(effective_job_types)
    effective_vocal_cache_enabled = vocal_cache is not None
    in_memory_profile: dict[str, Any] = {"by_job_type": {}}

    initial_gpu = sample_gpu_telemetry(runtime.device) if config.telemetry_enabled else None
    fp_key: str | None = _compute_fp_key(initial_gpu)
    field_sources = dict(config.tuning_field_sources or {})
    if config.tuning_field_sources is None:
        if config.chunk_target_sec is not None:
            field_sources.setdefault("chunk_target_sec", "cli")
        if config.enable_prefetch:
            field_sources.setdefault("prefetch", "cli")
        if config.idle_unload_sec != 120.0:
            field_sources.setdefault("idle_unload_sec", "cli")

    def _active_profile() -> dict[str, Any] | None:
        if tuning_store is not None and fp_key is not None:
            stored = tuning_store.get_profile(fp_key)
            if in_memory_profile.get("degraded"):
                merged = dict(stored) if isinstance(stored, dict) else {"by_job_type": {}}
                merged["degraded"] = True
                if "degraded_chunk_cap_sec" in in_memory_profile:
                    prev_cap = merged.get("degraded_chunk_cap_sec")
                    mem_cap = float(in_memory_profile["degraded_chunk_cap_sec"])
                    merged["degraded_chunk_cap_sec"] = (
                        min(float(prev_cap), mem_cap)
                        if isinstance(prev_cap, (int, float))
                        else mem_cap
                    )
                return merged
            return stored
        return (
            in_memory_profile
            if (in_memory_profile.get("degraded") or in_memory_profile.get("by_job_type"))
            else None
        )

    def _resolve_current_tuning(gpu_snap: dict[str, Any] | None) -> ResolvedTuning:
        return resolve_tuning(
            mode=config.tuning_mode,
            preference=config.tuning_preference,
            runtime=runtime,
            requested_prefetch=config.enable_prefetch,
            requested_idle_unload_sec=config.idle_unload_sec,
            requested_chunk_target_sec=config.chunk_target_sec,
            prefetch_capable=prefetch_capable,
            vocal_cache_enabled=effective_vocal_cache_enabled,
            vram_limit_mib=config.vram_limit_mib,
            wait_limit_sec=config.wait_limit_sec,
            engine_id=engine.engine_id if engine is not None else None,
            field_sources=field_sources,
            gpu_snapshot=gpu_snap if fp_key is not None else None,
            profile=_active_profile(),
        )

    current_tuning: ResolvedTuning = _resolve_current_tuning(initial_gpu)
    for warn_msg in current_tuning.warnings:
        LOGGER.warning("Local tuning notice: %s", warn_msg)

    capabilities: dict[str, Any] = {
        "job_types": effective_job_types,
        "engines": [engine.engine_id] if engine is not None else [],
        "engine": engine.engine_id if engine is not None else None,
        "backend": engine.engine_id if engine is not None else None,
        "device": runtime.device,
        "dtype": runtime.dtype,
        "chunk_target_sec": current_tuning.chunk_target_sec,
        "voiceprint": voiceprint_extractor is not None,
        "voiceprint_backend": (
            voiceprint_extractor.embedder_id if voiceprint_extractor is not None else None
        ),
        "voiceprint_backends": (
            [voiceprint_extractor.embedder_id] if voiceprint_extractor is not None else []
        ),
        "voiceprint_model": (
            voiceprint_extractor.embedding_model_id if voiceprint_extractor is not None else None
        ),
        "audio_codecs": list(SUPPORTED_AUDIO_CODECS),
        "prefer_compact_nas_audio": True,
        "lyrics_align": lyrics_aligner is not None,
        "lyrics_aligner": lyrics_aligner.aligner_id if lyrics_aligner is not None else None,
        "lyrics_separator": (
            lyrics_separator.separator_id if lyrics_separator is not None else None
        ),
    }
    if "text_embed" in effective_job_types:
        capabilities.update(
            text_embed=True,
            embedding_model=text_embedder.model_id,
            embedding_dim=text_embedder.embedding_dim,
        )
    if "ebook_tts" in effective_job_types:
        capabilities.update(ebook_tts=True, tts_model=ebook_tts.tts_model_id)
    if "ebook_translate" in effective_job_types:
        capabilities.update(
            ebook_translate=True,
            translation_model=ebook_translator.translation_model_id,
        )
    if can_after_chunk:
        capabilities["after_chunk"] = True

    last_active = time.monotonic()
    models_active = False
    active_model_family: str | None = None

    tracker = WorkerStatusTracker(
        worker_name=config.worker_name,
        server_url=config.server_url,
        job_types=tuple(effective_job_types),
        engine_id=engine.engine_id if engine is not None else None,
        device=runtime.device,
        dtype=runtime.dtype,
        voiceprint_model=(
            voiceprint_extractor.embedding_model_id if voiceprint_extractor is not None else None
        ),
        poll_interval_sec=config.poll_interval_sec,
        idle_unload_sec=current_tuning.idle_unload_sec,
    )

    def _telemetry_snapshot() -> dict[str, Any] | None:
        if not config.telemetry_enabled:
            return None
        loaded, active_id = tracker.telemetry_state()
        return build_worker_telemetry(
            device=runtime.device,
            models_loaded=loaded,
            active_job_id=active_id,
            tuning=current_tuning,
        )

    prefetcher: _BoundedPrefetcher | None = (
        _BoundedPrefetcher(
            config,
            client,
            capabilities,
            telemetry_provider=_telemetry_snapshot,
        )
        if (current_tuning.prefetch and prefetch_capable)
        else None
    )

    def _sync_tuning_runtime() -> None:
        nonlocal prefetcher
        capabilities["chunk_target_sec"] = current_tuning.chunk_target_sec
        tracker.set_idle_unload_sec(current_tuning.idle_unload_sec)
        want_prefetch = bool(current_tuning.prefetch and prefetch_capable)
        if want_prefetch:
            if prefetcher is None:
                prefetcher = _BoundedPrefetcher(
                    config,
                    client,
                    capabilities,
                    telemetry_provider=_telemetry_snapshot,
                )
            else:
                prefetcher.update_capabilities(capabilities)
                prefetcher.set_enabled(True)
        elif prefetcher is not None:
            # Pause new prefetch claims without dropping any already-claimed prefetched lease.
            prefetcher.set_enabled(False)

    def _reevaluate_tuning_at_boundary() -> None:
        nonlocal fp_key, current_tuning
        latest_gpu = sample_gpu_telemetry(runtime.device) if config.telemetry_enabled else None
        resolved_now = False
        if fp_key is None and runtime.device.startswith("cuda") and config.telemetry_enabled:
            new_fp = _compute_fp_key(latest_gpu)
            if new_fp is not None:
                fp_key = new_fp
                resolved_now = True

        prev_tuple = (
            current_tuning.strategy,
            current_tuning.chunk_target_sec,
            current_tuning.prefetch,
            current_tuning.idle_unload_sec,
            current_tuning.source,
        )
        current_tuning = _resolve_current_tuning(latest_gpu)
        _sync_tuning_runtime()
        new_tuple = (
            current_tuning.strategy,
            current_tuning.chunk_target_sec,
            current_tuning.prefetch,
            current_tuning.idle_unload_sec,
            current_tuning.source,
        )
        if resolved_now or new_tuple != prev_tuple:
            for warn_msg in current_tuning.warnings:
                LOGGER.warning("Local tuning notice: %s", warn_msg)
            LOGGER.info(
                "Updated local tuning at safe job boundary: mode=%s, pref=%s, strategy=%s, source=%s, chunk=%.0fs, idle_unload=%.0fs, prefetch=%s",
                current_tuning.mode,
                current_tuning.preference,
                current_tuning.strategy,
                current_tuning.source,
                current_tuning.chunk_target_sec,
                current_tuning.idle_unload_sec,
                current_tuning.prefetch,
            )

    status_log_handler: logging.Handler | None = None
    status_server: StatusWebServer | None = None
    if config.status_port > 0:
        status_log_handler = tracker.attach_logger()
        status_server = StatusWebServer(
            tracker,
            host=config.status_host,
            port=config.status_port,
        )
        status_server.start()
        LOGGER.info("Local status dashboard listening on %s", status_server.url)

    model_families = {
        "transcribe": (engine, voiceprint_extractor),
        "lyrics_align": (lyrics_separator, lyrics_aligner),
        "text_embed": (text_embedder,),
        "ebook_tts": (ebook_tts,),
        "ebook_translate": (ebook_translator,),
    }

    def _unload_family(family: str) -> None:
        for model in model_families[family]:
            if model is not None:
                model.unload()

    def _unload_all() -> None:
        nonlocal models_active, active_model_family
        for family in model_families:
            _unload_family(family)
        models_active = False
        active_model_family = None
        tracker.mark_models_unloaded()

    def _prepare_model_family(target_family: str) -> None:
        nonlocal active_model_family
        if active_model_family is not None and active_model_family != target_family:
            _unload_family(active_model_family)
        active_model_family = target_family

    LOGGER.info(
        "Worker '%s' started (proto=v%d, server=%s, job_types=%s, after_chunk=%s, prefetch=%s, engine=%s, device=%s/%s, voiceprint=%s, poll=%.0fs)",
        config.worker_name,
        PROTOCOL_VERSION,
        config.server_url,
        ",".join(effective_job_types),
        can_after_chunk,
        prefetcher is not None,
        engine.engine_id if engine is not None else "none",
        runtime.device,
        runtime.dtype,
        voiceprint_extractor.embedding_model_id if voiceprint_extractor is not None else "disabled",
        config.poll_interval_sec,
    )
    consecutive_claim_errors = 0
    consecutive_job_failures = 0
    try:
        while not stop.is_set():
            _reevaluate_tuning_at_boundary()
            if prefetcher is not None and prefetcher.fatal_error is not None:
                raise prefetcher.fatal_error

            prefetched_item: _PrefetchedJob | None = None
            job: ClaimedJob | None = None
            if prefetcher is not None and prefetcher.has_ready():
                if "lyrics_align" in effective_job_types and lyrics_aligner is not None:
                    before_prefetch_caps = {
                        **capabilities,
                        "before_prefetch": True,
                        "job_types": ["lyrics_align"],
                    }
                    before_prefetch_caps.pop("priority_only", None)
                    try:
                        job = client.claim_job(
                            before_prefetch_caps,
                            telemetry=_telemetry_snapshot(),
                        )
                    except (WorkerAuthError, WorkerProtocolUpgradeError):
                        raise
                    except Exception as exc:
                        LOGGER.debug("before_prefetch lyrics check failed: %s", exc)
                if job is None:
                    candidate = prefetcher.pop_ready()
                    if candidate is not None:
                        if candidate.heartbeat.fatal_error is not None:
                            fatal = candidate.heartbeat.fatal_error
                            candidate.cleanup()
                            raise fatal
                        try:
                            client.report_progress(
                                candidate.job.job_id,
                                stage="chunking",
                                chunk=0,
                                total_chunks=0,
                                elapsed_sec=candidate.download_sec + candidate.preprocess_sec,
                                telemetry=_telemetry_snapshot(),
                            )
                        except JobCancelledError as exc:
                            LOGGER.info(
                                "Discarding prefetched job %s before inference (%s)",
                                candidate.job.job_id,
                                exc,
                            )
                            candidate.cleanup()
                        except (WorkerAuthError, WorkerProtocolUpgradeError):
                            candidate.cleanup()
                            raise
                        else:
                            prefetched_item = candidate
                            job = candidate.job
            claim_wait_sec = 0
            claim_elapsed = 0.0
            if job is None:
                if (
                    models_active
                    and (time.monotonic() - last_active) >= current_tuning.idle_unload_sec
                ):
                    LOGGER.info("Unloading idle models after %.0fs", current_tuning.idle_unload_sec)
                    _unload_all()
                if not config.once and sleep_fn is None and not stop.is_set():
                    max_wait = max(0.0, config.poll_interval_sec)
                    if models_active:
                        idle_left = max(
                            0.0,
                            current_tuning.idle_unload_sec - (time.monotonic() - last_active),
                        )
                        max_wait = min(max_wait, math.ceil(idle_left))
                    claim_wait_sec = min(25, int(max_wait))
                try:
                    claim_started = time.monotonic()
                    job = client.claim_job(
                        capabilities,
                        telemetry=_telemetry_snapshot(),
                        wait_sec=claim_wait_sec,
                    )
                    claim_elapsed = time.monotonic() - claim_started
                    consecutive_claim_errors = 0
                except (WorkerAuthError, WorkerProtocolUpgradeError):
                    raise
                except WorkerUnsupportedJobTypesError as exc:
                    dropped: list[str] = []
                    ebook_present = [jt for jt in effective_job_types if jt in EBOOK_JOB_TYPES]
                    if ebook_present:
                        dropped = ebook_present
                        effective_job_types = [
                            jt for jt in effective_job_types if jt not in EBOOK_JOB_TYPES
                        ]
                        for cap_key in (
                            "ebook_tts",
                            "tts_model",
                            "ebook_translate",
                            "translation_model",
                        ):
                            capabilities.pop(cap_key, None)
                    elif "text_embed" in effective_job_types:
                        dropped = ["text_embed"]
                        effective_job_types = [
                            jt for jt in effective_job_types if jt != "text_embed"
                        ]
                        for cap_key in ("text_embed", "embedding_model", "embedding_dim"):
                            capabilities.pop(cap_key, None)
                    if dropped and effective_job_types:
                        capabilities["job_types"] = list(effective_job_types)
                        if prefetcher is not None:
                            prefetcher.update_capabilities(capabilities)
                        consecutive_claim_errors = 0
                        LOGGER.warning(
                            "Server rejected job types (%s); dropping %s and continuing with %s",
                            exc,
                            ",".join(dropped),
                            ",".join(effective_job_types),
                        )
                        continue
                    raise WorkerProtocolUpgradeError(
                        "Server does not support any configured job types "
                        f"({','.join(effective_job_types)}): {exc}"
                    ) from exc
                except Exception as exc:
                    consecutive_claim_errors += 1
                    tracker.mark_claim_error(str(exc), consecutive_claim_errors)
                    LOGGER.warning(
                        "Transient claim error (attempt %d): %s",
                        consecutive_claim_errors,
                        exc,
                    )
                    if config.once:
                        raise
                    backoff = min(
                        60.0,
                        max(1.0, config.poll_interval_sec)
                        * (2 ** min(consecutive_claim_errors - 1, 3)),
                    )
                    if sleep_fn is not None:
                        sleep_fn(backoff)
                    else:
                        stop.wait(timeout=backoff)
                    continue

            if job is not None:
                models_active = True
                _prepare_model_family(
                    "transcribe" if job.job_type == "voiceprint_only" else job.job_type
                )
                outcome_sink: dict[str, Any] = {}
                try:
                    process_claimed_job(
                        job,
                        config,
                        client,
                        engine,
                        runtime,
                        voiceprint_extractor=voiceprint_extractor,
                        status_tracker=tracker,
                        lyrics_separator=lyrics_separator,
                        lyrics_aligner=lyrics_aligner,
                        text_embedder=text_embedder,
                        ebook_tts=ebook_tts,
                        ebook_translator=ebook_translator,
                        vocal_cache=vocal_cache,
                        capabilities=capabilities,
                        allow_after_chunk=can_after_chunk,
                        prefetched=prefetched_item,
                        on_start_prefetch=(
                            prefetcher.trigger
                            if (
                                prefetcher is not None
                                and current_tuning.prefetch
                                and job.job_type == "transcribe"
                            )
                            else None
                        ),
                        telemetry_provider=_telemetry_snapshot,
                        effective_chunk_target_sec=current_tuning.chunk_target_sec,
                        outcome_sink=outcome_sink,
                    )
                    consecutive_job_failures = 0
                    if fp_key is None:
                        _reevaluate_tuning_at_boundary()
                    current_tuning, degraded_now = record_job_outcome(
                        tuning_store,
                        fp_key,
                        current_tuning,
                        job_type=job.job_type,
                        success=True,
                        audio_duration_sec=outcome_sink.get("audio_duration_sec"),
                        wall_sec=outcome_sink.get("wall_sec"),
                        download_sec=outcome_sink.get("download_sec"),
                        peak_vram_mib=outcome_sink.get("peak_vram_mib"),
                        in_memory_profile=in_memory_profile,
                    )
                    if not degraded_now and job.job_type == "transcribe":
                        in_memory_profile["degraded"] = False
                        in_memory_profile.pop("degraded_chunk_cap_sec", None)
                    if degraded_now:
                        _sync_tuning_runtime()
                        LOGGER.warning(
                            "Peak VRAM exceeded local vram_limit_mib=%s; applying conservative tuning between jobs (prefetch=%s, idle_unload=%.0fs, chunk=%.0fs)",
                            current_tuning.vram_limit_mib,
                            current_tuning.prefetch,
                            current_tuning.idle_unload_sec,
                            current_tuning.chunk_target_sec,
                        )
                        _unload_all()
                except (WorkerAuthError, WorkerProtocolUpgradeError):
                    raise
                except JobCancelledError as exc:
                    if job.job_type in TEXT_JOB_TYPES:
                        _unload_family(job.job_type)
                        active_model_family = None
                        models_active = False
                        tracker.mark_models_unloaded()
                    if job.job_type not in EBOOK_JOB_TYPES:
                        LOGGER.info("Job %s stopped by server: %s", job.job_id, exc)
                except Exception as exc:
                    consecutive_job_failures += 1
                    LOGGER.exception("Job %s failed: %s", job.job_id, exc)
                    err_code, _ = _classify_job_error(exc)
                    if err_code == "inference_oom":
                        _unload_all()
                        if fp_key is None:
                            _reevaluate_tuning_at_boundary()
                        current_tuning, _ = record_job_outcome(
                            tuning_store,
                            fp_key,
                            current_tuning,
                            job_type=job.job_type,
                            success=False,
                            oom=True,
                            in_memory_profile=in_memory_profile,
                        )
                        _sync_tuning_runtime()
                        LOGGER.warning(
                            "Degraded local tuning after OOM (prefetch=%s, idle_unload=%.0fs, chunk=%.0fs)",
                            current_tuning.prefetch,
                            current_tuning.idle_unload_sec,
                            current_tuning.chunk_target_sec,
                        )
                    if not config.once and consecutive_job_failures >= 2:
                        fail_backoff = min(
                            60.0,
                            max(1.0, config.poll_interval_sec)
                            * (2 ** min(consecutive_job_failures - 2, 3)),
                        )
                        LOGGER.warning(
                            "Backing off %.1fs after %d consecutive job failures",
                            fail_backoff,
                            consecutive_job_failures,
                        )
                        if sleep_fn is not None:
                            sleep_fn(fail_backoff)
                        else:
                            stop.wait(timeout=fail_backoff)
                finally:
                    last_active = time.monotonic()
                if config.once:
                    break
                continue

            tracker.mark_idle()
            if config.once or stop.is_set():
                break

            if models_active and (time.monotonic() - last_active) >= current_tuning.idle_unload_sec:
                LOGGER.info("Unloading idle models after %.0fs", current_tuning.idle_unload_sec)
                _unload_all()

            if sleep_fn is not None:
                sleep_fn(config.poll_interval_sec)
            else:
                remaining_sleep = (
                    0.05
                    if claim_wait_sec > 0 and claim_elapsed >= max(0.5, claim_wait_sec * 0.8)
                    else max(0.0, config.poll_interval_sec - claim_elapsed)
                )
                if remaining_sleep > 0:
                    stop.wait(timeout=remaining_sleep)

        return 0
    finally:
        if prefetcher is not None:
            prefetcher.shutdown()
        tracker.mark_stopped()
        if status_server is not None:
            status_server.stop()
        if status_log_handler is not None:
            tracker.detach_logger(status_log_handler)
        _unload_all()
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
