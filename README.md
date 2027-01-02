# WildString Transcribe Worker

Cross-platform, stateless podcast transcription and speaker voiceprint worker for [WildString](https://github.com/qingmuhy744/wildstring).

- **Local CLI (`local`)**: One-command pipeline (`ffmpeg` 16 kHz normalization -> pluggable ASR/diarization engine -> speaker embedding & cue seeds -> WildString-compatible `segments.json` + `result.json`, plus optional `.srt` / `.txt`).
- **Pull Worker (`worker`)**: Stateless HTTP pull client (`--once` or daemon loop) with direct CDN audio fetch, same-origin NAS fallback, periodic lease heartbeats, and automatic VRAM unload when idle.
- **Pluggable Engine & Voiceprint Architecture**: `TranscriptionEngine` (`engines/`) and `VoiceprintBackend` (`voiceprint.py`) decouple model implementations (`moss-hf`, `moss-vllm` + default `campplus-onnx` 192-d ONNX / optional `wespeaker-resnet34-lm-onnx` / `ecapa-speechbrain`) from the invariant [Worker Protocol v1](docs/worker-protocol-v1.md) submission contract.
- **Cross-Platform Pure Python + Lightweight NAS Container**: No `.sh` scripts; supports Linux/Windows CUDA (`bfloat16`, 540s chunks), macOS Apple Silicon MPS (`float16`, 270s chunks), remote `vllm` servers, and a standalone lightweight CPU Docker image (`Dockerfile`) for `voiceprint_only` jobs on NAS (~260 MB RAM, zero PyTorch).

## Release v0.1.5

Use [Worker v0.1.5](https://github.com/qingmuhy744/wildstring-transcribe-worker/releases/tag/v0.1.5) with WildString v0.14.0. This release adds opt-in `ebook_tts` (ZONOS3-0.1B narration with 8 voice presets, `120s` default timeout, and pinned ModelScope revision + GGUF SHA-256 verification) and `ebook_translate` (Hy-MT3 translation) under [Worker Protocol v1](docs/worker-protocol-v1.md), plus automatic `422 invalid_worker_job_types` downgrade fallback against older servers. Explicit job filters and library grants still apply. Stop older nodes before an upgrade and restart them once the WildString v0.14.0 server is ready.

For a wheel installation, download the wheel and verify its SHA-256 against the release checksums. In a Python 3.11–3.13 virtual environment, install only the extras needed by this node. For local MOSS, ONNX voiceprints and lyrics alignment together, run:

```bash
python -m pip install './wildstring_transcribe_worker-0.1.5-py3-none-any.whl[all,lyrics-align]'
wildstring-transcribe check
```

The wheel does not bundle model weights, FFmpeg or GPU drivers. Use the source archive for the `uv` and Makefile examples below. For lyrics, grant the node access to the target music library in WildString.

## Prerequisites

- Python `>=3.11,<3.14`
- `ffmpeg` and `ffprobe` on `PATH` for audio jobs
- [`uv`](https://docs.astral.sh/uv/) (recommended)

## Installation

### 1. Linux / Windows (NVIDIA CUDA)

Install core dependencies + ML extras (PyTorch CUDA wheels matching your driver, e.g. `cu128`/`cu130` for RTX 50-series):

```bash
uv sync --extra all --extra lyrics-align
```

### 2. macOS (Apple Silicon M1/M2/M3/M4 MPS)

```bash
uv sync --extra all --extra lyrics-align
```

Runtime automatically selects `mps`, `float16`, `270s` chunks, and lightweight ONNX CPU (`campplus-onnx`, 27 MB model, ~260 MB RSS), keeping unified memory under ~3.5 GB.

### 3. Lightweight Voiceprint-Only / Remote vLLM Mode (Zero PyTorch)

```bash
uv sync --extra voiceprint-onnx
```

- Remote vLLM transcription + local CAM++ voiceprints: `--engine moss-vllm --vllm-base-url http://<host>:8000/v1`
- Standalone NAS voiceprint-only worker (or via [Dockerfile](Dockerfile)):

```bash
docker build -t wildstring-transcribe-worker:voiceprint .
docker run -d --name wildstring-vp-worker \
  -e WILDSTRING_SERVER_URL="http://wildstring:8000" \
  -e WILDSTRING_WORKER_TOKEN="<worker_token>" \
  -v wildstring-vp-models:/data/models \
  wildstring-transcribe-worker:voiceprint
```

## Reusing Local Model Weights

By default, `wildstring-transcribe` checks:
1. CLI flags `--model` / `--voiceprint-model` / `--embed-model`
2. Environment variables `WILDSTRING_TRANSCRIBE_MODEL` / `WILDSTRING_CAMPPLUS_MODEL` / `WILDSTRING_WESPEAKER_MODEL` / `WILDSTRING_ECAPA_MODEL` / `WILDSTRING_EMBED_MODEL`
3. Cache directory `$WILDSTRING_TRANSCRIBE_CACHE_DIR` (defaults to `~/.cache/wildstring-transcribe/`):
   - `~/.cache/wildstring-transcribe/moss-transcribe-diarize`
   - `~/.cache/wildstring-transcribe/qwen3-embedding-0.6b`
   - `~/.cache/wildstring-transcribe/voiceprint/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` (auto-downloaded on first run if absent)
   - `~/.cache/wildstring-transcribe/spkrec-ecapa-voxceleb` (optional `ecapa-speechbrain` backend)
4. Hugging Face Hub defaults when local cache is absent.

## Usage

### Environment Diagnostics

```bash
uv run wildstring-transcribe check
```

### Local Single-File Transcription

Generates `segments.json` (ready to load in WildString Web/Android) and `result.json` (full segments, 192-d cluster centroids, cue seeds, chunk plan, metrics), with optional `--formats json,srt,txt`:

```bash
uv run wildstring-transcribe local podcast.mp3 \
  --out-dir ./out/ep407 \
  --formats json,srt,txt \
  --hotwords "徐涛,吴承瀚,雅娴,光遗传学"
```

Using a remote vLLM endpoint (`--engine moss-vllm` or legacy `--backend vllm`):

```bash
uv run wildstring-transcribe local podcast.mp3 \
  --engine moss-vllm \
  --vllm-base-url http://127.0.0.1:8000/v1 \
  --out-dir ./out/ep407
```

### Local Lyrics Forced Alignment (Static → Dynamic LRC / ELRC)

Align plain static lyrics or calibrate an existing drifted LRC while preserving original lyric text verbatim (requires `--extra lyrics-align`, e.g. `make sync-lyrics`):

```bash
uv run --extra lyrics-align wildstring-transcribe align-lyrics song.flac \
  --lyrics lyrics.txt \
  --out-dir ./out/song-lyrics \
  --lead-ms 80
```

Outputs `aligned.lrc`, `aligned.elrc` (word-timed), and `wildstring_lyrics.json` (`wildstring.sidecar.lyrics.v1` compatible). Automatically routes Chinese songs to native Hanzi CTC (`wav2vec2-large-xlsr-53-chinese-zh-cn`) and English/multilingual songs to `MMS-FA`.

### Text embeddings (source checkout)

Use the existing `hf` extra for text-only machines. The `all` extra also includes it. To measure one query/document pair locally or run a text-only worker with the server credentials below, run the corresponding command.

```bash
uv run --frozen --extra hf wildstring-transcribe embed-text \
  --query "什么是光遗传学？" --document "光遗传学用光控制神经元的活动。" \
  --instruction "查找回答问题的播客片段"
uv run --frozen --extra hf wildstring-transcribe worker --job-types text_embed --embed-batch-size 8 --poll-interval 1
```

`embed-text` prints JSON with the model ID, dimension, device, dtype, cosine similarity and elapsed seconds including model load. Omit `--instruction` for the default retrieval prompt. Both commands accept `--device`, `--dtype` and `--embed-model`. Use a local copy of [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) for offline use. WildString v0.13.0 requires the canonical model ID and 1024 dimensions. A mirror (`org/model`) reports its own ID. To use mirrored weights, pass their local path to `--embed-model` so the worker reports the canonical ID.

WildString v0.13.0 waits up to 2.75 seconds for an interactive query vector. The example polls every second on an idle text node. The default 30-second interval can miss that window. Cold model loads and other jobs can also delay a query, in which case search falls back to keyword matching.

For [Worker Protocol v1 §3.8](docs/worker-protocol-v1.md#38-text_embed-文本向量), the server should match `capabilities.job_types` containing `text_embed`, `text_embed: true`, `embedding_model` and `embedding_dim`. Return `job_id`, `job_type: "text_embed"`, `lease_sec` and `items: [{id, text, purpose, instruction?}]`. Queries receive an instruction and documents are encoded verbatim. The worker posts `protocol_version: 1`, `job_type`, `worker_name`, the same model and dimension, ordered `vectors: [{id, embedding}]` and `metrics` (`elapsed_sec`, `item_count`, `peak_vram_mib`). The server can store these L2-normalized float32 vectors in pgvector. No audio download is involved.

### WildString Pull Worker

Copy `.env.example` to `.env` (gitignored; restrict with `chmod 600 .env`) or `~/.config/wildstring-transcribe/worker.env` so tokens never appear in shell history:

```bash
cp .env.example .env
chmod 600 .env
# Edit WILDSTRING_SERVER_URL, WILDSTRING_WORKER_TOKEN, WILDSTRING_WORKER_NAME, ...
```

The CLI automatically loads `./.env` (fallback `~/.config/wildstring-transcribe/worker.env`) with precedence **CLI flags > shell env vars > `.env` > defaults** (override with `--env-file <path>` or disable with `--no-env-file`).

By default, `make worker`, `make worker-once` and the corresponding Paseo scripts (`worker`, `worker-once`) enable podcast and audiobook transcription, voiceprints, lyrics alignment and text embeddings. The CLI defaults to `--job-types auto` and skips lyrics alignment or text embeddings independently when optional modules are missing. For servers without `text_embed` support, set an explicit audio job list until both sides are upgraded. Models load on demand. Set `--job-types transcribe,voiceprint_only` or `WILDSTRING_WORKER_JOB_TYPES` to restrict the node. Existing explicit settings take precedence. The voiceprint-only container keeps its single job type.

Run once to drain a single queued job and exit:

```bash
uv run --frozen --extra all --extra lyrics-align wildstring-transcribe worker --once
```

Run as a background daemon:

```bash
uv run --frozen --extra all --extra lyrics-align wildstring-transcribe worker
```

Enable the optional zero-dependency read-only status web UI (`/` dashboard, `/api/status` JSON, `/healthz` probe):

```bash
# Local loopback only (default host 127.0.0.1)
make worker

# Expose over Tailscale / LAN (override host/port via Makefile or CLI flags)
make worker STATUS_HOST=0.0.0.0 STATUS_PORT=8765
# or directly:
uv run --extra all --extra lyrics-align wildstring-transcribe worker --status-host 0.0.0.0 --status-port 8765
```

All worker options can also be passed via CLI flags or `WILDSTRING_*` environment variables (`WILDSTRING_SERVER_URL`, `WILDSTRING_WORKER_TOKEN`, `WILDSTRING_WORKER_NAME`, `WILDSTRING_POLL_INTERVAL`, `WILDSTRING_IDLE_UNLOAD_SEC`, `WILDSTRING_LEASE_HEARTBEAT_SEC`, `WILDSTRING_STATUS_HOST`, `WILDSTRING_STATUS_PORT`, `WILDSTRING_VOICEPRINT_BACKEND`, `WILDSTRING_VOICEPRINT_THREADS`, `WILDSTRING_TUNING_MODE`, `WILDSTRING_TUNING_PREFERENCE`, `WILDSTRING_VRAM_LIMIT_MIB`, `WILDSTRING_WAIT_LIMIT_SEC`, `WILDSTRING_WORKER_PREFETCH` / `--prefetch` / `--no-prefetch`, `WILDSTRING_DISABLE_VOCAL_CACHE`, `WILDSTRING_LOG_LEVEL`, etc.). Pass `--log-level DEBUG` to inspect per-request `httpx` traffic.

### Audiobook chapters

Workers advertising `audiobook` accept authorized audiobook chapters through the same V1 job endpoint. Grant book libraries separately in WildString. The server supplies chapter audio only. No ebook or speaker embeddings are required. Hardware memory and tuning identity use driver samples only. PyTorch reports process counters separately.

Set `WILDSTRING_WORKER_JOB_TYPES` or pass `--job-types` on each machine. Choose the workload independently of the narration mode. A change takes effect on restart.

| Workload | Job types |
| --- | --- |
| Audiobook chapters, including storytelling | `audiobook` |
| Podcast episodes and speaker backfill | `transcribe,voiceprint_only` |
| Lyrics alignment | `lyrics_align` |
| Text embeddings | `text_embed` |
| Ebook narration and translation | `ebook_tts,ebook_translate` |
| Audio jobs and text embeddings with installed dependencies | `auto` |
| Books and podcasts, including speaker backfill | `audiobook,transcribe,voiceprint_only` |

Book and music grants in WildString still apply. Use WildString v0.9.1-alpha.9 or later before enabling `audiobook`. The `transcribe` capability alone only receives podcast episodes.

### Ebook narration and translation

Use this source checkout with WildString v0.14.0 or later. Grant the node access to the relevant book libraries. Each job discloses one paragraph to the node. Enable either or both jobs explicitly with `--job-types` or `WILDSTRING_WORKER_JOB_TYPES`. The default `auto` and the voiceprint-only container leave both disabled.

**Narration** uses the upstream [ZONOS3 GGUF runtime](https://github.com/Zyphra/ZONOS3-Mini/tree/main/servers/ggml). Build its `zonos3-cli` target with the ggml and zyphra-textnorm submodules, CMake, C++ and Rust. Put the executable on PATH or pass `--zonos3-cli /path/to/zonos3-cli`. The first request downloads the two GGUF files from [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini/tree/main/gguf) into the worker model cache. FFmpeg with `libopus` gives compact Opus audio. WAV is the fallback.

```bash
uv run --frozen wildstring-transcribe worker --job-types ebook_tts
uv run --frozen wildstring-transcribe worker --job-types ebook_tts --tts-model-path /models/zonos3/gguf
```

`--tts-model-path` accepts `hf://org/repo`, `modelscope://org/repo` or a directory containing `backbone-ptq.gguf`, `zac-keep2.gguf` and any required upstream voice files. Downloads for the default `Zyphra/ZONOS3-Mini` repo pin both Hugging Face and ModelScope revisions and verify the GGUF SHA-256 digests before moving files into place. Each `zonos3-cli` / `ffmpeg` subprocess is bounded by `--zonos3-timeout-sec` (default `120` seconds). If a mixed worker connects to an older WildString server that returns HTTP 422 `invalid_worker_job_types`, it drops unsupported ebook types (and then `text_embed` if needed) so audio jobs continue without stalling; ebook-only workers fail fast with a protocol upgrade error. The CLI uses its native default device in auto mode. Use `--device cuda` with a CUDA build or `--device cpu` for CPU inference.

**Voices** in this checkout extend the 8 Zyphra presets in v0.1.5 to [12 standard voice IDs](docs/worker-protocol-v1.md#39-ebook_tts-电子书段落朗读). Upgrade all narration workers before dispatching the new IDs. The worker uses the first matching file in this order.

1. A local `voices/<voice_id>.npy` in the GGUF directory overrides any standard voice. Keep overrides identical across nodes and clients using the same model ID.
2. The package includes four Mandarin voices from CSEMOTIONS. Use `zh_male_1` and `zh_female_1` for literary narration or `zh_male_2` and `zh_female_2` for broadcast reading. They require no separate voice download.
3. For the eight Zyphra presets, the worker loads the corresponding file under `gguf/voices/` and downloads it on demand when using a model hub. For offline use, provision the two GGUF files and the Zyphra voices you plan to use.

**Translation** loads [Hy-MT3-1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B) on the first request with the existing `hf` extra. Use `--translation-model-path` for local Transformers weights. Alternatively, point `--translation-base-url` at a trusted OpenAI-compatible chat server such as a local GGUF server. The endpoint receives the paragraph and takes precedence over local weights. It receives no Worker token. Use a server that accepts unauthenticated requests from this node.

```bash
uv run --frozen --extra hf wildstring-transcribe worker --job-types ebook_tts,ebook_translate
uv run --frozen wildstring-transcribe worker --job-types ebook_translate \
  --translation-base-url http://127.0.0.1:8080/v1 --translation-model tencent/Hy-MT3-1.8B
```

`--tts-model` and `--translation-model` set the public model IDs. They default to `Zyphra/ZONOS3-Mini` and `tencent/Hy-MT3-1.8B`. Keep local paths in the separate path settings. See [the environment equivalents](.env.example) and [Worker Protocol v1 §§3.9–3.10](docs/worker-protocol-v1.md#39-ebook_tts-电子书段落朗读).

The worker unloads the previous local model family before switching between MOSS, lyrics alignment, Qwen3, narration and translation. Idle unloading follows `--idle-unload-sec`. Each ZONOS3 subprocess releases memory on exit. An external chat server manages its own memory, so budget for it separately if it shares the GPU.

### Local Tuning & Protocol v1 Notes

```bash
# Default auto: conservative baseline (540/270/180s, no prefetch) on unmeasured hardware;
# auto-enables batch (360s + 1-slot prefetch) on verified RTX 5060 Laptop (moss-hf bf16)
# or after >=2 / >=180s local transcribe samples when VRAM is healthy.
WILDSTRING_TUNING_PREFERENCE=auto uv run --frozen --extra all --extra lyrics-align wildstring-transcribe worker

# Explicit throughput vs low-latency song-wait preferences (capped by device baseline & budgets)
WILDSTRING_TUNING_PREFERENCE=batch uv run wildstring-transcribe worker        # targets 360s + 1-slot prefetch
WILDSTRING_TUNING_PREFERENCE=interactive uv run wildstring-transcribe worker  # targets 180s + 1-slot prefetch

# Bounded wait target (bounds chunk downward only; e.g. 60s picks 180s interactive on 6-7x RTX 5060)
WILDSTRING_TUNING_MODE=bounded WILDSTRING_WAIT_LIMIT_SEC=60 uv run --frozen --extra all --extra lyrics-align wildstring-transcribe worker

# Fixed mode or explicit locks (CLI > env > .env always take precedence over auto)
WILDSTRING_TUNING_MODE=fixed WILDSTRING_CHUNK_SEC=240 uv run wildstring-transcribe worker --no-prefetch
```

- **Single-slot prefetch & idle unload defaults**: Background prefetch is bounded to 1 slot shared by batch podcast episodes and queued audiobook chapters. It never runs under `--once` or on nodes with neither `transcribe` nor `audiobook` (reported as `prefetch: false` in telemetry), and pausing it at a safe boundary never drops an already-claimed lease. Default `idle_unload_sec` stays `120s` (tightened to `<= 60s` only under tight VRAM or OOM degradation; never auto-extended).
- **Vocal stem cache**: Enabled by default (`--no-vocal-cache` / `WILDSTRING_DISABLE_VOCAL_CACHE=1` disables) and active **only** when `lyrics_align` is configured on the worker; reuses separated vocals across lyrics edits on the same audio, and reports `vocal_cache_enabled: false` when disabled or when `lyrics_align` is not enabled.
- **Worker Protocol v1 compatibility**: All worker requests require `X-WildString-Worker-Protocol: 1`. The claim and complete request bodies also include `"protocol_version": 1` (HTTP `426 Upgrade Required` stops the worker immediately with exit code `3`). Always upgrade the WildString server and worker nodes together.

See [docs/worker-protocol-v1.md](docs/worker-protocol-v1.md) for the complete server contract, [docs/voiceprint-benchmark.md](docs/voiceprint-benchmark.md) for the voiceprint model benchmark, and [docs/lyrics-alignment-benchmark.md](docs/lyrics-alignment-benchmark.md) for the lyrics forced-alignment benchmark.

## Offline handwriting OCR evaluation

Keep cropped line images and the UTF-8 JSONL manifest under `runs/`. Provide one object per line. Image paths are absolute or relative to the manifest. The baseline is the stored OCR output, which may be an empty string.

```json
{"image":"lines/001.png","ground_truth":"王明","baseline_text":"王铭","category":"中文人名"}
```

Check the manifest and image paths and score the baseline using only the standard library.

```bash
uv run --frozen python scripts/eval_handwriting_ocr.py \
  --manifest runs/handwriting/manifest.jsonl --output-dir runs/handwriting/dry --dry-run
```

For inference, prepare a separate Python environment with PaddleOCR 3.x and PaddlePaddle 3.x (`paddlepaddle-gpu` for CUDA). Use an unpacked [PP-OCRv5_mobile_rec inference model](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html) and run the script in that environment. Set `--device gpu:0` to use CUDA.

```bash
python scripts/eval_handwriting_ocr.py \
  --manifest runs/handwriting/manifest.jsonl --output-dir runs/handwriting/mobile \
  --model-dir pretrained/PP-OCRv5_mobile_rec_infer --device cpu
```

`report.md` and `report.json` aggregate scores overall and by category. CER divides total character edits by total reference characters. Exact match counts whole lines, preserving case, spaces and punctuation. P50/P95 cover single-image predictions including the first image and decoding, excluding model initialization. Peak memory is process RSS on Linux/macOS or peak working set on Windows with `psutil`. GPU memory is peak Paddle CUDA tensor allocation. Unmeasured values appear as `null` in JSON and `未测` in Markdown.

## Development

```bash
make setup
make check
make test
```

Or with `uv` directly:

```bash
uv sync
uv run ruff check src tests scripts
uv run pytest -v
```

## License

[Apache-2.0](LICENSE)

The four bundled Mandarin speaker embeddings come from [ATH-MaaS/CSEMOTIONS](https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS) (Apache-2.0). See the [third-party notice](src/wildstring_transcribe/voices/NOTICE.txt) for the source speakers and pinned Baybook revision.

Thanks to [kyoro1123/baybook](https://github.com/kyoro1123/baybook) ([GPL-3.0](https://github.com/kyoro1123/baybook/blob/main/LICENSE)) for inspiring the ZONOS3-Mini and Hy-MT3 1.8B reading workflow across devices and compute nodes, especially the handling of punctuation and natural pauses.
