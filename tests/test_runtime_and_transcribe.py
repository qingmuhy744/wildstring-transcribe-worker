"""Tests for device runtime resolution, prompt building, and vLLM backend."""

from __future__ import annotations

import types
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from wildstring_transcribe.runtime import resolve_runtime
from wildstring_transcribe.transcribe import MossVllmBackend, build_prompt


def _fake_torch(*, cuda: bool = False, bf16: bool = False, mps: bool = False):
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: cuda,
            is_bf16_supported=lambda: bf16,
        ),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: mps),
        ),
    )


def test_resolve_runtime_cuda_bf16_and_fp16() -> None:
    rt_bf16 = resolve_runtime(torch_module=_fake_torch(cuda=True, bf16=True))
    assert rt_bf16.device == "cuda:0"
    assert rt_bf16.dtype == "bfloat16"
    assert rt_bf16.chunk_target_sec == 540.0
    assert rt_bf16.voiceprint_device == "cuda"

    rt_fp16 = resolve_runtime(torch_module=_fake_torch(cuda=True, bf16=False))
    assert rt_fp16.device == "cuda:0"
    assert rt_fp16.dtype == "float16"
    assert rt_fp16.chunk_target_sec == 540.0
    assert rt_fp16.voiceprint_device == "cuda"


def test_resolve_runtime_mps() -> None:
    rt = resolve_runtime(torch_module=_fake_torch(mps=True))
    assert rt.device == "mps"
    assert rt.dtype == "float16"
    assert rt.chunk_target_sec == 270.0
    assert rt.voiceprint_device == "cpu"


def test_resolve_runtime_cpu_and_fallbacks() -> None:
    cpu_torch = _fake_torch()
    rt_auto = resolve_runtime(torch_module=cpu_torch)
    assert rt_auto.device == "cpu"
    assert rt_auto.dtype == "float32"
    assert rt_auto.chunk_target_sec == 180.0
    assert rt_auto.voiceprint_device == "cpu"

    rt_cuda_req = resolve_runtime(device="cuda", dtype="bf16", torch_module=cpu_torch)
    assert rt_cuda_req.device == "cpu"
    assert rt_cuda_req.dtype == "float32"

    rt_mps_req = resolve_runtime(device="mps", dtype="fp16", torch_module=cpu_torch)
    assert rt_mps_req.device == "cpu"
    assert rt_mps_req.dtype == "float32"


def test_build_prompt_hotwords_dedup_and_cap() -> None:
    prompt = build_prompt(
        hotwords=[" 徐涛 ", "雅娴", "徐涛", "", "吴承瀚", "光遗传学"],
        max_hotwords=3,
    )
    assert prompt.endswith("热词提示：徐涛、雅娴、吴承瀚")
    assert "光遗传学" not in prompt


def test_vllm_backend_json_and_sse(tmp_path: Path) -> None:
    wav_path = tmp_path / "chunk.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")

    seen_urls: list[str] = []
    seen_bodies: list[bytes] = []

    def json_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_bodies.append(request.read())
        return httpx.Response(
            200,
            json={
                "text": "[0.1][S01]你好世界[0.9]",
                "usage": {"prompt_tokens": 100, "completion_tokens": 25},
            },
        )

    client_json = httpx.Client(transport=httpx.MockTransport(json_handler))
    backend = MossVllmBackend(
        base_url="http://127.0.0.1:8000/v1",
        model="moss-test",
        api_key="k-123",
        client=client_json,
    )
    out = backend.transcribe_chunk(wav_path, prompt="test prompt", max_new_tokens=1024)
    assert seen_urls == ["http://127.0.0.1:8000/v1/audio/transcriptions"]
    assert b"moss-test" in seen_bodies[0]
    assert out.prompt_tokens == 100
    assert out.generated_tokens == 25
    assert len(out.segments) == 1
    assert out.segments[0].text == "你好世界"

    sse_payload = (
        'data: {"choices":[{"delta":{"content":"[0.2][S01]流式"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"测试[0.9]"}}],'
        '"usage":{"prompt_tokens":55,"completion_tokens":12}}\n\n'
        "data: [DONE]\n\n"
    )

    def sse_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=sse_payload.encode("utf-8"),
            headers={"Content-Type": "text/event-stream"},
        )

    client_sse = httpx.Client(transport=httpx.MockTransport(sse_handler))
    backend_sse = MossVllmBackend(
        base_url="http://127.0.0.1:8000/",
        model="moss-test",
        client=client_sse,
    )
    out_sse = backend_sse.transcribe_chunk(wav_path, prompt="test prompt", max_new_tokens=1024)
    assert out_sse.prompt_tokens == 55
    assert out_sse.generated_tokens == 12
    assert len(out_sse.segments) == 1
    assert out_sse.segments[0].text == "流式测试"
