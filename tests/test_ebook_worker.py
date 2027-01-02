"""Wave 14A Worker v1 wire format, lease and model lifetime checks."""

import base64
import json
import shutil
import sys
import threading
from importlib import resources
from pathlib import Path
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
import soundfile as sf

from wildstring_transcribe import cli, worker
from wildstring_transcribe.ebook_translate import DEFAULT_TRANSLATION_MODEL, EbookTranslationTooLong
from wildstring_transcribe.ebook_tts import (
    BUNDLED_VOICE_IDS,
    DEFAULT_TTS_MODEL,
    EbookAudioTooLarge,
    EbookTtsTimeoutError,
    TtsAudioOutput,
    Zonos3Backend,
)
from wildstring_transcribe.runtime import WorkerRuntime
from wildstring_transcribe.schemas import EBOOK_JOB_TYPES, ClaimedJob
from wildstring_transcribe.worker import (
    WildStringWorkerClient,
    WorkerAuthError,
    WorkerConfig,
    WorkerProtocolUpgradeError,
    run_worker_loop,
)

CPU = WorkerRuntime("cpu", "float32", 180, "cpu")
SERVER = "https://nas.example"
CLI_ARGS = ["--no-env-file", "worker", "--server", SERVER, "--token", "test"]
TTS = {
    "job_id": "cj_1",
    "lease_sec": 600,
    "job_type": "ebook_tts",
    "text": "那晚桥上的雾很浓，don’t look back——他对自己说……",
    "voice_id": "warm_narrator",
    "tts_model": DEFAULT_TTS_MODEL,
}
TRANSLATE = {
    "job_id": "cj_2",
    "lease_sec": 600,
    "job_type": "ebook_translate",
    "text": "Project Hail Mary launched before dawn.",
    "target_lang": "zh-CN",
    "translation_model": DEFAULT_TRANSLATION_MODEL,
}
TRANSLATION = "「圣母计划」在黎明前发射升空。"
CAPS = {
    "job_types": list(EBOOK_JOB_TYPES),
    "ebook_tts": True,
    "tts_model": DEFAULT_TTS_MODEL,
    "ebook_translate": True,
    "translation_model": DEFAULT_TRANSLATION_MODEL,
}


def client_with(handler, sleep=lambda _: None, *, name="pc"):
    return WildStringWorkerClient(
        SERVER,
        "test",
        name,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_sleep_fn=sleep,
    )


@pytest.fixture
def backends():
    tts = Mock(tts_model_id=DEFAULT_TTS_MODEL, cancel_event=None)
    # Two entries in the segment table. Mirror worker_ebook.go's offset calculation below.
    packet = b"OggS\x00" + bytes(21) + b"\x02\x13\x01OpusHead"
    tts.synthesize.return_value = TtsAudioOutput("opus", 4820, packet)
    translator = Mock(translation_model_id=DEFAULT_TRANSLATION_MODEL, cancel_event=None)
    translator.translate.return_value = TRANSLATION
    return {"ebook_tts": tts, "ebook_translator": translator}


def test_wire_contract_and_retry_after_lost_response(backends):
    calls = []
    uploads = []
    jobs = iter([TTS, TRANSLATE])
    stop = threading.Event()

    def handler(request):
        action = request.url.path.rsplit("/", 1)[1]
        calls.append((action, json.loads(request.content), request.headers))
        if action == "claim":
            if job := next(jobs, None):
                return httpx.Response(200, json=job)
            stop.set()
            return httpx.Response(204)
        if action == "complete":
            uploads.append(request.content)
            if calls[-2][0] != "complete":
                raise httpx.ReadTimeout("response lost")
            return httpx.Response(200, json={"ok": True, "idempotent": True})
        return httpx.Response(200)

    cfg = WorkerConfig(SERVER, "test", "pc", job_types=EBOOK_JOB_TYPES)
    assert run_worker_loop(cfg, client_with(handler), None, CPU, **backends, stop_event=stop) == 0
    assert [c[0] for c in calls] == ["claim", "progress", "complete", "complete"] * 2 + ["claim"]
    assert all(headers["x-wildstring-worker-protocol"] == "1" for _, _, headers in calls)
    assert uploads[0] == uploads[1] and uploads[2] == uploads[3]
    for i, job, stage in [(0, TTS, "synthesizing"), (4, TRANSLATE, "translating")]:
        _, body, headers = calls[i]
        assert body["wait_sec"] == 25 and body["protocol_version"] == 1
        assert headers["authorization"] == "Bearer test"
        assert {key: body["capabilities"][key] for key in CAPS} == CAPS
        progress = calls[i + 1][1]
        assert progress["stage"] == stage
        assert progress["telemetry"]["active_job_id"] == job["job_id"]
        assert job["text"] not in str(progress)
        _, data, headers = calls[i + 2]
        _, retry, retry_headers = calls[i + 3]
        assert retry == data
        assert (
            headers["idempotency-key"]
            == retry_headers["idempotency-key"]
            == f"{job['job_id']}:complete:pc"
        )
        metrics = data.pop("metrics")
        assert metrics["elapsed_sec"] >= 0 and metrics["peak_vram_mib"] is None
        if job is TTS:
            audio = base64.b64decode(data.pop("audio_base64"), validate=True)
            assert 28 <= len(audio) <= 16 << 20
            assert audio[:5] == b"OggS\x00" and audio[26] > 0
            assert audio.startswith(b"OpusHead", 27 + audio[26])
            expected = {"format": "opus", "tts_model": DEFAULT_TTS_MODEL, "duration_ms": 4820}
        else:
            expected = {"translation": TRANSLATION, "translation_model": DEFAULT_TRANSLATION_MODEL}
        assert data == {
            "job_type": job["job_type"],
            "worker_name": "pc",
            "protocol_version": 1,
            **expected,
        }
    backends["ebook_tts"].synthesize.assert_called_once_with(TTS["text"], TTS["voice_id"])
    backends["ebook_translator"].translate.assert_called_once_with(TRANSLATE["text"], "zh-CN")


@pytest.mark.parametrize("voice_id", sorted(BUNDLED_VOICE_IDS))
@pytest.mark.parametrize("override", [False, True])
def test_worker_narrates_with_bundled_or_local_voice(tmp_path, monkeypatch, voice_id, override):
    backend = Zonos3Backend(model_path=str(tmp_path))
    for name in ("backbone-ptq.gguf", "zac-keep2.gguf"):
        (tmp_path / name).write_bytes(b"GGUF")
    filename = f"{voice_id}.npy"
    if override:
        (tmp_path / "voices").mkdir()
        voice = tmp_path / "voices" / filename
        np.save(voice, np.ones(192, dtype="<f4"))
    else:
        voice = resources.files("wildstring_transcribe") / "voices" / filename

    speakers = []
    actions = []

    def fake_cli(command, *, timeout_sec):
        if "--request" in command:
            path = Path(command[command.index("--request") + 1])
            body = json.loads(path.read_text(encoding="utf-8"))
            speakers.append(base64.b64decode(body["speaker_embedding_base64"]))
        else:
            sf.write(command[command.index("--generate") + 2], np.zeros(4410), 44100)
        return 0

    def handler(request):
        action = request.url.path.rsplit("/", 1)[1]
        actions.append(action)
        if action == "claim":
            return httpx.Response(200, json=TTS | {"voice_id": voice_id})
        return httpx.Response(200)

    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(backend, "_run", fake_cli)
    cfg = WorkerConfig(SERVER, "test", "pc", job_types=("ebook_tts",), once=True)
    assert run_worker_loop(cfg, client_with(handler), None, CPU, ebook_tts=backend) == 0
    assert actions == ["claim", "progress", "complete"]
    assert speakers == [voice.read_bytes()]


@pytest.mark.parametrize("mode", ["priority_only", "prefetch_only", "before_prefetch"])
def test_temporary_claim_omits_ebook_capabilities(mode):
    types = ["transcribe", "audiobook"] if mode == "prefetch_only" else ["lyrics_align"]
    caps = {
        **CAPS,
        mode: True,
        "job_types": list(worker.SUPPORTED_JOB_TYPES),
        "text_embed": True,
        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        "embedding_dim": 1024,
    }

    sent = []

    def handler(request):
        sent.append(json.loads(request.content)["capabilities"])
        return httpx.Response(204)

    client = client_with(handler)
    assert client.claim_job(caps) is None
    assert caps["ebook_tts"] and caps["ebook_translate"]
    assert client.claim_job({**CAPS, mode: True}) is None
    assert sent == [{mode: True, "job_types": types}]


@pytest.mark.parametrize(
    ("job", "key", "value"),
    [
        (TTS, "voice_id", "alice"),
        (TTS, "voice_id", "zh_male_3"),
        (TTS, "voice_id", []),
        (TTS, "tts_model", None),
        (TTS, "text", " \t"),
        (TTS, "text", 42),
        (TTS, "tts_model", "different"),
        (TRANSLATE, "target_lang", "zh"),
        (TRANSLATE, "target_lang", None),
        (TRANSLATE, "translation_model", " "),
        (TRANSLATE, "text", None),
        (TRANSLATE, "lease_sec", 0),
    ],
)
def test_invalid_job_released_once_without_retry(job, key, value):
    requests = []
    raw = job.copy()
    if value is None:
        raw.pop(key)
    else:
        raw[key] = value

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=raw)

    assert client_with(handler).claim_job(CAPS) is None
    claim, fail = requests
    assert claim.url.path.endswith("/claim")
    assert fail.url.path.endswith(f"/{job['job_id']}/fail")
    body = json.loads(fail.content)
    assert body["error_code"] == f"invalid_{job['job_type']}_job"
    assert body["retryable"] is False and job["text"] not in str(body)


@pytest.mark.parametrize(
    ("endpoint", "status", "body"),
    [
        (endpoint, status, {"detail": code})
        for endpoint in ("progress", "complete", "fail")
        for status, code in (
            (403, "book_access_revoked"),
            (403, "worker_not_authorized"),
            (409, "ebook_paragraph_changed"),
            (409, "job_lease_lost"),
            (401, "unknown"),
        )
    ]
    + [("progress", 200, {"cancelled": True}), ("fail", 200, {"cancelled": True})],
)
def test_revoke_discards_only_this_job(backends, endpoint, status, body, caplog):
    actions = []
    stop = threading.Event()
    if endpoint == "fail":
        backends["ebook_tts"].synthesize.side_effect = RuntimeError("inference error")

    def handler(request):
        action = request.url.path.rsplit("/", 1)[1]
        actions.append(action)
        if action == "claim":
            if actions.count("claim") == 1:
                return httpx.Response(200, json=TTS)
            stop.set()
            return httpx.Response(200, json=TRANSLATE)
        if "/cj_1/" in request.url.path and action == endpoint:
            return httpx.Response(status, json=body)
        return httpx.Response(200)

    cfg = WorkerConfig(SERVER, "test", "pc", job_types=EBOOK_JOB_TYPES)
    run_worker_loop(cfg, client_with(handler), None, CPU, **backends, stop_event=stop)
    assert actions == ["claim", "progress"] + ([endpoint] if endpoint != "progress" else []) + [
        "claim",
        "progress",
        "complete",
    ]
    assert backends["ebook_tts"].synthesize.call_count == int(endpoint != "progress")
    assert not caplog.records


@pytest.mark.parametrize("retry", [None, "complete", "fail"])
def test_heartbeat_revocation_preempts_model_failure_or_upload_retry(backends, retry):
    actions = []
    translator = backends["ebook_translator"]

    def handler(request):
        action = request.url.path.rsplit("/", 1)[1]
        actions.append(action)
        if action == "claim":
            return httpx.Response(200, json=TRANSLATE)
        if action == "progress" and actions.count(action) > 1:
            return httpx.Response(403, json={"error": "book_access_revoked"})
        if action == retry:
            raise httpx.ReadTimeout("response lost")
        return httpx.Response(200)

    def wait_for_revoke(*args):
        assert translator.cancel_event.wait(5)

    def translate(*args):
        wait_for_revoke()
        raise RuntimeError("cancelled mid-inference")

    if retry is None:
        translator.translate.side_effect = translate
    elif retry == "fail":
        translator.translate.side_effect = RuntimeError("inference error")
    cfg = WorkerConfig(
        SERVER, "test", "pc", once=True, job_types=EBOOK_JOB_TYPES, lease_heartbeat_sec=1
    )
    run_worker_loop(cfg, client_with(handler, wait_for_revoke), None, CPU, **backends)
    assert actions == ["claim", "progress"] + ([retry] if retry else []) + ["progress"]


@pytest.mark.parametrize(
    ("endpoint", "status", "body"),
    [
        ("claim", 401, {}),
        ("claim", 403, {}),
        ("progress", 401, {"error": "invalid_worker_token"}),
        ("progress", 401, {"detail": "worker_auth_required"}),
        ("complete", 403, {"error": {"code": "worker_auth_required"}}),
        ("fail", 401, {"code": "invalid_worker_token"}),
    ],
)
def test_only_worker_authentication_errors_exit(backends, endpoint, status, body):
    def handler(request):
        if request.url.path.endswith("/" + endpoint):
            return httpx.Response(status, json=body)
        return httpx.Response(200, json=TTS if endpoint != "fail" else TTS | {"voice_id": ""})

    cfg = WorkerConfig(SERVER, "test", "pc", job_types=EBOOK_JOB_TYPES, once=True)
    with pytest.raises(WorkerAuthError):
        run_worker_loop(cfg, client_with(handler), None, CPU, **backends)


@pytest.mark.parametrize(
    "job,code",
    [(TTS, "upload_failed"), (TRANSLATE, "invalid_ebook_translate_job")],
)
def test_oversized_audio_or_prompt_never_uploaded_or_logged(backends, caplog, job, code):
    actions = []

    def handler(request):
        actions.append((request.url.path.rsplit("/", 1)[1], json.loads(request.content)))
        return httpx.Response(200, json=job)

    backends["ebook_tts"].synthesize.side_effect = EbookAudioTooLarge(TTS["text"])
    backends["ebook_translator"].translate.side_effect = EbookTranslationTooLong(TRANSLATE["text"])
    cfg = WorkerConfig(SERVER, "test", "pc", job_types=EBOOK_JOB_TYPES, once=True)
    run_worker_loop(cfg, client_with(handler), None, CPU, **backends)
    assert [a for a, _ in actions] == ["claim", "progress", "fail"]
    assert actions[-1][1]["error_code"] == code
    assert actions[-1][1]["retryable"] is False
    assert job["text"] not in caplog.text + str(actions)


def test_cli_job_types_model_precedence_and_lightweight_startup(monkeypatch, tmp_path):
    run = Mock(return_value=0)
    monkeypatch.setattr(cli, "run_worker_loop", run)
    monkeypatch.setenv("WILDSTRING_WORKER_JOB_TYPES", "ebook_tts,ebook_translate")
    monkeypatch.delenv("WILDSTRING_NO_VOICEPRINT", raising=False)
    monkeypatch.setenv("WILDSTRING_WORKER_TTS_MODEL", "  vendor/narrator ")
    monkeypatch.setenv("WILDSTRING_WORKER_TRANSLATION_MODEL", "  vendor/translator ")
    monkeypatch.setenv("WILDSTRING_WORKER_ZONOS3_CLI", sys.executable)
    monkeypatch.setenv("WILDSTRING_WORKER_TRANSLATION_BASE_URL", "http://localhost:8080/v1")
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    assert cli.main([*CLI_ARGS, "--tts-model-path", str(tmp_path)]) == 0
    config, _, engine, _ = run.call_args.args
    assert config.job_types == EBOOK_JOB_TYPES and engine is None
    kwargs = run.call_args.kwargs
    assert kwargs["voiceprint_extractor"] is kwargs["text_embedder"] is None
    assert kwargs["ebook_tts"].tts_model_id == "vendor/narrator"
    assert kwargs["ebook_tts"].directory == tmp_path
    assert kwargs["ebook_translator"].translation_model_id == "vendor/translator"

    assert (
        cli.main([*CLI_ARGS, "--job-types", "ebook_translate", "--translation-model", " 本地 "])
        == 0
    )
    assert run.call_args.kwargs["ebook_tts"] is None
    assert run.call_args.kwargs["ebook_translator"].translation_model_id == "本地"
    assert cli.main([*CLI_ARGS, "--job-types", "ebook_tts", "--tts-model", " a/b "]) == 0
    assert run.call_args.kwargs["ebook_tts"].tts_model_id == "a/b"
    assert run.call_args.kwargs["ebook_translator"] is None

    monkeypatch.delenv("WILDSTRING_WORKER_TRANSLATION_BASE_URL")
    monkeypatch.setenv("WILDSTRING_WORKER_ZONOS3_CLI", "missing-zonos3-test")
    with pytest.raises(SystemExit, match="ebook_tts requires"):
        cli.main([*CLI_ARGS, "--job-types", "ebook_tts"])
    with pytest.raises(SystemExit, match="ebook_translate requires.*extra hf"):
        cli.main([*CLI_ARGS, "--job-types", "ebook_translate"])
    monkeypatch.setattr(cli, "_build_backends", lambda *args, **kwargs: (None, Mock()))
    assert cli.main([*CLI_ARGS, "--job-types", "voiceprint_only"]) == 0
    assert run.call_args.kwargs["ebook_tts"] is run.call_args.kwargs["ebook_translator"] is None


@pytest.mark.parametrize(
    "kind,flag", [("ebook_tts", "--tts-model"), ("ebook_translate", "--translation-model")]
)
@pytest.mark.parametrize("value", [" \t", "a\x00b", "图" * 86])
def test_model_id_validation_before_claim(kind, flag, value):
    with pytest.raises(SystemExit, match="1–256 UTF-8 bytes"):
        cli.main([*CLI_ARGS, "--job-types", kind, flag, value])


def test_single_capability_and_exact_utf8_limit(backends):
    claims = []
    model_id = "图" * 85 + "a"
    backends["ebook_tts"].tts_model_id = model_id

    def handler(request):
        claims.append(json.loads(request.content)["capabilities"])
        return httpx.Response(204)

    cfg = WorkerConfig(SERVER, "test", "pc", job_types=("ebook_tts",), once=True)
    run_worker_loop(cfg, client_with(handler), None, CPU, **backends)
    (caps,) = claims
    assert caps["job_types"] == ["ebook_tts"] and caps["tts_model"] == model_id
    assert "ebook_translate" not in caps and "translation_model" not in caps
    job = ClaimedJob.from_dict(TTS | {"tts_model": f" {model_id} "})
    assert job.tts_model == model_id


@pytest.mark.parametrize("status,attempts,retryable", [(422, 1, False), (503, 3, True)])
def test_failed_upload_honors_server_retry_policy(backends, status, attempts, retryable):
    uploads = []
    failures = []

    def handler(request):
        if request.url.path.endswith("/claim"):
            return httpx.Response(200, json=TRANSLATE)
        if request.url.path.endswith("/complete"):
            uploads.append(request.headers["idempotency-key"])
            return httpx.Response(status)
        if request.url.path.endswith("/fail"):
            failures.append((request.headers["idempotency-key"], json.loads(request.content)))
        return httpx.Response(200)

    cfg = WorkerConfig(SERVER, "test", "书房", once=True, job_types=("ebook_translate",))
    run_worker_loop(cfg, client_with(handler, name="书房"), None, CPU, **backends)
    assert uploads == ["cj_2:complete:%E4%B9%A6%E6%88%BF"] * attempts
    ((key, failure),) = failures
    assert key == "cj_2:fail:%E4%B9%A6%E6%88%BF" and failure["worker_name"] == "书房"
    assert failure["error_code"] == "upload_failed" and failure["retryable"] is retryable


def test_model_family_switch_and_idle_release(monkeypatch, backends):
    trace = []
    stop = threading.Event()
    jobs = iter(
        [
            "transcribe",
            "ebook_tts",
            "ebook_tts",
            "text_embed",
            "ebook_translate",
            "transcribe",
            "ebook_translate",
        ]
    )
    engine = Mock(spec=worker.TranscriptionEngine, engine_id="moss-hf", model_name="moss")
    embedder = Mock(model_id="qwen", embedding_dim=1024)
    for name, model in {"moss": engine, "qwen": embedder, **backends}.items():
        model.unload.side_effect = lambda key=name: trace.append(f"unload {key}")

    now = 0
    monkeypatch.setattr(worker.time, "monotonic", lambda: now)

    def claim(*args, **kwargs):
        nonlocal now
        if kind := next(jobs, None):
            return ClaimedJob("cj", "", None, None, job_type=kind)
        now += 150
        return None

    def idle(_seconds):
        assert trace[-1] == "unload ebook_translator"
        stop.set()

    def process(job, *args, **kwargs):
        trace.append(job.job_type)

    monkeypatch.setattr(worker, "process_claimed_job", process)
    cfg = WorkerConfig(
        SERVER, "test", "pc", job_types=("transcribe", "text_embed", *EBOOK_JOB_TYPES)
    )
    run_worker_loop(
        cfg,
        Mock(claim_job=claim),
        engine,
        CPU,
        **backends,
        text_embedder=embedder,
        stop_event=stop,
        sleep_fn=idle,
    )
    assert trace[:12] == [
        "transcribe",
        "unload moss",
        "ebook_tts",
        "ebook_tts",
        "unload ebook_tts",
        "text_embed",
        "unload qwen",
        "ebook_translate",
        "unload ebook_translator",
        "transcribe",
        "unload moss",
        "ebook_translate",
    ]


def test_422_invalid_job_types_drops_ebook_then_text_embed(monkeypatch, backends):
    claims = []
    sleeps = []
    stop = threading.Event()
    engine = Mock(spec=worker.TranscriptionEngine, engine_id="moss-hf", model_name="moss")
    embedder = Mock(model_id="qwen", embedding_dim=1024)

    def handler(request):
        caps = json.loads(request.content)["capabilities"]
        claims.append(caps)
        if any(t in EBOOK_JOB_TYPES for t in caps["job_types"]):
            return httpx.Response(422, json={"detail": "invalid_worker_job_types"})
        stop.set()
        return httpx.Response(204)

    cfg = WorkerConfig(SERVER, "test", "pc", job_types=("transcribe", *EBOOK_JOB_TYPES))
    assert (
        run_worker_loop(
            cfg,
            client_with(handler),
            engine,
            CPU,
            **backends,
            stop_event=stop,
            sleep_fn=sleeps.append,
        )
        == 0
    )
    assert sleeps == []
    assert len(claims) == 2
    assert set(EBOOK_JOB_TYPES).issubset(claims[0]["job_types"])
    assert claims[1]["job_types"] == ["transcribe"]
    for removed in ("ebook_tts", "tts_model", "ebook_translate", "translation_model"):
        assert removed not in claims[1]

    # v0.12.4 compatibility: mixed transcribe + text_embed drops text_embed.
    embed_claims = []
    stop2 = threading.Event()

    def embed_handler(request):
        caps = json.loads(request.content)["capabilities"]
        embed_claims.append(caps)
        if "text_embed" in caps["job_types"]:
            return httpx.Response(422, json={"detail": "invalid_worker_job_types"})
        stop2.set()
        return httpx.Response(204)

    cfg2 = WorkerConfig(SERVER, "test", "pc", job_types=("transcribe", "text_embed"))
    assert (
        run_worker_loop(
            cfg2,
            client_with(embed_handler),
            engine,
            CPU,
            text_embedder=embedder,
            stop_event=stop2,
            sleep_fn=sleeps.append,
        )
        == 0
    )
    assert sleeps == []
    assert embed_claims[1]["job_types"] == ["transcribe"]
    for removed in ("text_embed", "embedding_model", "embedding_dim"):
        assert removed not in embed_claims[1]


def test_422_invalid_job_types_ebook_only_fails_fast(backends):
    def handler(request):
        return httpx.Response(422, json={"detail": "invalid_worker_job_types"})

    cfg = WorkerConfig(SERVER, "test", "pc", job_types=("ebook_tts",))
    with pytest.raises(WorkerProtocolUpgradeError):
        run_worker_loop(cfg, client_with(handler), None, CPU, **backends)


def test_tts_timeout_fails_non_retryable_without_text_leak(backends, caplog):
    failures = []

    def handler(request):
        if request.url.path.endswith("/claim"):
            return httpx.Response(200, json=TTS)
        if request.url.path.endswith("/fail"):
            failures.append(json.loads(request.content))
        return httpx.Response(200)

    backends["ebook_tts"].synthesize.side_effect = EbookTtsTimeoutError(TTS["text"])
    cfg = WorkerConfig(SERVER, "test", "pc", job_types=("ebook_tts",), once=True)
    run_worker_loop(cfg, client_with(handler), None, CPU, **backends)
    assert len(failures) == 1
    assert failures[0]["error_code"] == "worker_internal_error"
    assert failures[0]["retryable"] is False
    assert TTS["text"] not in caplog.text + str(failures)
