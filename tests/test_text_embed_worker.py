"""Offline Worker Protocol v1 tests for text-only jobs."""

import json
import sys
import threading
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

from wildstring_transcribe.runtime import WorkerRuntime
from wildstring_transcribe.schemas import ClaimedJob, TextEmbedItem
from wildstring_transcribe.worker import WildStringWorkerClient, WorkerConfig, run_worker_loop

CPU = WorkerRuntime("cpu", "float32", 180, "cpu")
MODEL = "Qwen/Qwen3-Embedding-0.6B"
JOB = {
    "job_id": "job-1",
    "job_type": "text_embed",
    "lease_sec": 600,
    "items": [
        {"id": "q", "text": "甜点", "purpose": "query", "instruction": "搜索菜谱"},
        {"id": "d2", "text": " 蛋糕 ", "purpose": "document"},
        {"id": "d1", "text": "面包", "purpose": "document"},
    ],
}


def client_with(handler):
    return WildStringWorkerClient(
        "https://nas.example",
        "test",
        "pc",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_text_embed_claim_batches_completion_and_idle_unload():
    requests = []
    stop = threading.Event()
    embedder = Mock(model_id=MODEL, embedding_dim=1024)
    rows = np.eye(3, 1024, dtype=np.float32)
    embedder.encode.side_effect = [rows[:2], rows[2:]]

    def handler(request):
        action = request.url.path.split("/")[-1]
        requests.append((action, json.loads(request.content), request.headers))
        if action == "claim":
            return (
                httpx.Response(200, json={"job": JOB})
                if len(requests) == 1
                else httpx.Response(204)
            )
        return httpx.Response(200, json={"ok": True})

    def idle(_seconds):
        embedder.unload.assert_called_once()
        stop.set()

    cfg = WorkerConfig("https://nas.example", "test", "pc", idle_unload_sec=0, embed_batch_size=2)
    run_worker_loop(
        cfg, client_with(handler), None, CPU, text_embedder=embedder, stop_event=stop, sleep_fn=idle
    )
    assert [r[0] for r in requests] == [
        "claim",
        "progress",
        "progress",
        "progress",
        "complete",
        "claim",
    ]
    _, claim, headers = requests[0]
    assert headers["x-wildstring-worker-protocol"] == "1"
    assert claim["protocol_version"] == 1
    caps = claim["capabilities"]
    assert caps["job_types"] == ["text_embed"]
    assert caps["text_embed"] and caps["embedding_model"] == MODEL and caps["embedding_dim"] == 1024
    assert not caps["engines"] and not caps["voiceprint"]
    assert not claim["telemetry"]["tuning"]["prefetch"]
    assert [
        (body["stage"], body["chunk"], body["total_chunks"]) for _, body, _ in requests[1:4]
    ] == [("embedding", 0, 2), ("embedding", 1, 2), ("embedding", 2, 2)]
    assert [call.args[0] for call in embedder.encode.call_args_list] == [
        [
            TextEmbedItem("q", "甜点", "query", "搜索菜谱"),
            TextEmbedItem("d2", " 蛋糕 ", "document"),
        ],
        [TextEmbedItem("d1", "面包", "document")],
    ]
    _, result, headers = requests[4]
    assert headers["idempotency-key"] == "job-1:complete:pc"
    metrics = result.pop("metrics")
    assert metrics["elapsed_sec"] >= 0
    assert metrics["item_count"] == 3 and metrics["peak_vram_mib"] is None
    assert result == {
        "protocol_version": 1,
        "job_type": "text_embed",
        "worker_name": "pc",
        "embedding_model": MODEL,
        "embedding_dim": 1024,
        "vectors": [
            {"id": item["id"], "embedding": row.tolist()}
            for item, row in zip(JOB["items"], rows, strict=True)
        ],
    }


def test_heartbeat_renews_during_inference_and_metrics_use_selected_cuda_device(monkeypatch):
    cuda = Mock()
    cuda.max_memory_allocated.return_value = 1536 * 1024**2
    monkeypatch.setitem(sys.modules, "torch", Mock(cuda=cuda))
    heartbeat = threading.Event()
    completed = []

    def handler(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/claim"):
            return httpx.Response(200, json=JOB)
        if request.url.path.endswith("/complete"):
            completed.append(body)
        if (
            threading.current_thread() is not threading.main_thread()
            and body["stage"] == "embedding"
        ):
            heartbeat.set()
        return httpx.Response(200)

    def encode(batch):
        assert heartbeat.wait(timeout=5)
        return np.eye(len(batch), 1024, dtype=np.float32)

    cfg = WorkerConfig(
        "https://nas.example",
        "test",
        "pc",
        once=True,
        lease_heartbeat_sec=1,
        telemetry_enabled=False,
    )
    embedder = Mock(model_id=MODEL, embedding_dim=1024, encode=encode)
    runtime = WorkerRuntime("cuda:1", "bfloat16", 540, "cuda")
    run_worker_loop(cfg, client_with(handler), None, runtime, text_embedder=embedder)
    cuda.reset_peak_memory_stats.assert_called_once_with("cuda:1")
    cuda.max_memory_allocated.assert_called_once_with("cuda:1")
    assert completed[0]["metrics"]["peak_vram_mib"] == 1536


@pytest.mark.parametrize("status", [200, 409])
def test_cancel_after_first_batch_never_completes_or_fails(status):
    actions = []

    def handler(request):
        action = request.url.path.split("/")[-1]
        actions.append(action)
        if action == "claim":
            return httpx.Response(200, json=JOB)
        if action == "progress" and json.loads(request.content)["chunk"] == 1:
            return httpx.Response(status, json={"cancelled": True})
        return httpx.Response(200)

    embedder = Mock(model_id=MODEL, embedding_dim=1024)
    embedder.encode.return_value = np.eye(2, 1024, dtype=np.float32)
    cfg = WorkerConfig("https://nas.example", "test", "pc", once=True, embed_batch_size=2)
    run_worker_loop(cfg, client_with(handler), None, CPU, text_embedder=embedder)
    embedder.encode.assert_called_once()
    assert actions == ["claim", "progress", "progress"]


@pytest.mark.parametrize(
    "items",
    [
        [],
        {},
        [None],
        JOB["items"] * 2,
        *[
            [JOB["items"][0] | change]
            for change in (
                {"id": ""},
                {"text": " "},
                {"purpose": "unknown"},
                {"instruction": 3},
            )
        ],
    ],
)
def test_invalid_items_rejected_at_claim(items):
    with pytest.raises(ValueError, match="text_embed"):
        ClaimedJob.from_dict(JOB | {"items": items})


def test_invalid_text_job_is_released_without_retry():
    calls = []

    def handler(request):
        calls.append((request.url.path, json.loads(request.content)))
        if request.url.path.endswith("/claim"):
            return httpx.Response(200, json=JOB | {"items": []})
        return httpx.Response(200)

    assert client_with(handler).claim_job({}) is None
    path, body = calls[1]
    assert path.endswith("/job-1/fail")
    assert body["error_code"] == "invalid_text_embed_job"
    assert body["retryable"] is False
