# WildString Transcription Worker Protocol v1

`PROTOCOL_VERSION = 1`

> **Strict Protocol v1**: Workers send `X-WildString-Worker-Protocol: 1` and `"protocol_version": 1` on `claim` and `complete` against `/api/v1/podcasts/transcription-jobs/...`. Only protocol version `1` is accepted (no legacy compatibility flags such as `supports_prefetch`); HTTP `426 Upgrade Required` is treated as a fatal protocol mismatch that stops the worker immediately (CLI exit code `3`).

This document defines the HTTP pull contract between stateless compute nodes (`wildstring-transcribe worker`) and the WildString NAS server, as well as the model-agnostic transcript payload shared with cloud-ASR executors (such as Google Gemini Audio or Cloud Speech-to-Text).

## 1. Architecture & Responsibility Boundary

- **Worker (Compute Node: Linux/Windows CUDA, macOS Apple Silicon MPS, remote vLLM, or standalone NAS lightweight CPU container)**
  - Stateless; holds no database, no LLM API keys, and no user credentials.
  - Pluggable internal execution layers (`TranscriptionEngine` + `VoiceprintBackend`): different ASR/diarization models (`moss-hf`, `moss-vllm`, future WhisperX/FunASR/two-stage models) and speaker embedders (`campplus-onnx` 192-d default, `wespeaker-resnet34-lm-onnx` 256-d, `ecapa-speechbrain` 192-d) normalize to the same global timeline and **submit the exact same Worker Protocol v1 payload**.
  - Supports both full `transcribe` jobs (ASR + diarization + optional voiceprints) and lightweight `voiceprint_only` jobs (extracting cluster centroids and cue seeds over pre-transcribed `input_segments`, e.g. in a dedicated NAS worker container after cloud ASR).
  - Encodes `text_embed` jobs directly from text. The server owns document selection, indexing, retrieval and storage.
  - Narrates or translates one authorized paragraph per `ebook_tts` or `ebook_translate` job. Only the server owns book grants, paragraph hashes and cached results.
  - Pulls queued jobs matching its advertised `capabilities`. For audio jobs it downloads audio (direct RSS source with `audio_sha256` / duration DAI check first, compact/original NAS audio fallback), normalizes to 16 kHz mono WAV, runs the selected pipeline, and submits standardized results with idempotent retries.
- **WildString Server (NAS)**
  - Owns worker authentication (`transcription_workers` table storing SHA-256 hashes of per-node bearer tokens), user library isolation, job lease scheduling, and SSE notifications (`GET /api/v1/events`).
  - All worker routes live under `/api/v1/podcasts/transcription-jobs/...` (`podcasts` is already exempt from `LibraryAccess` music-library middleware) and authenticate solely via a dedicated worker bearer dependency.
  - Performs cross-episode voiceprint registry matching (`podcast_people`), Show Notes pinyin/homophone alignment (`pypinyin`), deterministic `glossary` replacement, optional cloud LLM minimal-edit guardrails (`agent_ai`), and persistence — identically whether transcripts come from a remote compute worker or a server-side cloud ASR provider.

## 2. Authentication & Token Isolation

Every worker request to WildString MUST include:

```http
Authorization: Bearer <worker_token>
X-WildString-Worker-Protocol: 1
```

- Worker tokens are scoped solely to transcription job lifecycle endpoints and job-scoped audio fallback downloads (`GET /api/v1/podcasts/transcription-jobs/{job_id}/audio`).
- Worker tokens are **never** sent to `source_audio_url` (public RSS/podcast CDNs) or across cross-origin HTTP redirects.
- Workers reject non-`http(s)` audio URLs and cap streaming downloads at `1 GiB` (`MAX_AUDIO_BYTES`, matching WildString's podcast audio limit).
- A `401` or `403` on `/claim`, or an explicit `invalid_worker_token` or `worker_auth_required` from WildString, terminates the worker (exit 2). A job-scoped `401`, `403` or `409` without such a code invalidates that job. HTTP `426 Upgrade Required` stops the worker for a protocol upgrade (exit 3).
- Model downloads and translation endpoints receive no WildString credentials.

## 3. Endpoints

### 3.1 Claim a Job

`POST /api/v1/podcasts/transcription-jobs/claim`

Request:
```json
{
  "worker_name": "company-pc",
  "protocol_version": 1,
  "wait_sec": 25,
  "capabilities": {
    "job_types": ["transcribe", "audiobook", "voiceprint_only", "lyrics_align", "text_embed"],
    "text_embed": true,
    "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
    "embedding_dim": 1024,
    "engines": ["moss-hf"],
    "engine": "moss-hf",
    "backend": "moss-hf",
    "device": "cuda:0",
    "dtype": "bfloat16",
    "chunk_target_sec": 540.0,
    "voiceprint": true,
    "voiceprint_backend": "campplus-onnx",
    "voiceprint_backends": ["campplus-onnx"],
    "voiceprint_model": "campplus-zh-cn-192",
    "audio_codecs": ["opus", "ogg", "mp3", "m4a", "aac", "flac", "wav"],
    "prefer_compact_nas_audio": true,
    "lyrics_align": true,
    "lyrics_aligner": "auto",
    "lyrics_separator": "demucs",
    "after_chunk": true
  },
  "telemetry": {
    "gpu": {
      "name": "NVIDIA GeForce RTX 5060 Laptop GPU",
      "utilization_pct": 12,
      "used_mib": 3417,
      "total_mib": 8151,
      "temperature_c": 58,
      "allocated_mib": 2902,
      "reserved_mib": 3072,
      "peak_mib": 2935
    },
    "models_loaded": true,
    "active_job_id": null,
    "version": "0.1.6",
    "tuning": {
      "mode": "auto",
      "source": "default",
      "preference": "auto",
      "strategy": "batch",
      "prefetch": true,
      "idle_unload_sec": 120.0,
      "chunk_target_sec": 360.0,
      "vocal_cache_enabled": true
    }
  }
}
```

Top-level `telemetry` whitelist (optional on both `/claim` and `/progress`, NEVER nested inside `capabilities`):
- `gpu` (optional): omitted when unavailable / CPU / MPS / before the first background sample completes, or an object containing **only present** fields from `{name, utilization_pct, used_mib, total_mib, temperature_c, allocated_mib, reserved_mib, peak_mib}` (numeric fields omitted when unavailable).
- `models_loaded`: `bool`
- `active_job_id`: `str | null` (the node's currently active foreground primary job; lease/prefetch/suspended ownership is derived server-side).
- `version`: `str`
- `tuning`: `{mode: "auto"|"bounded"|"fixed", source: "default"|"file"|"env"|"cli"|"measured", preference: "auto"|"batch"|"interactive", strategy: "baseline"|"batch"|"interactive"|"custom", prefetch: bool, idle_unload_sec: number, chunk_target_sec: number, vocal_cache_enabled: bool, vram_limit_mib?: int, wait_limit_sec?: number}`.
- Hardware sampling is strictly **non-blocking** on `/claim` and `/progress` critical paths: it reuses an in-memory cache (`5s` TTL, `30s` max serve window while a single coalesced background daemon thread refreshes with a `4s` subprocess timeout), omits `gpu` if no fresh sample is ready yet, never proactively imports `torch` or initializes a CUDA context, and works without enabling the local HTTP status server (`status_port = 0`). Logs, URLs, credentials, file paths, lyrics, and history are **never** included.

Temporary claims omit `text_embed`, `ebook_tts` and `ebook_translate` from `job_types` and omit their flags, model IDs and embedding dimension. See §§3.9–3.10 for opt-in ebook capabilities.

Scheduling capability flags in `capabilities`:
- `after_chunk: true`: advertised **only** when the node supports both `transcribe` and `lyrics_align` with chunk checkpointing enabled (disabled via `--no-after-chunk`).
- `priority_only: true` + `job_types: ["lyrics_align"]`: temporary override sent **only** at a safe podcast chunk boundary when `progress` returned `priority_pending: true`. Claims at most one `after_chunk` priority song; `204` resumes immediately.
- `before_prefetch: true` + `job_types: ["lyrics_align"]`: temporary override sent after the current transcription finishes and before switching to an already-prefetched episode or chapter (without overwriting resident node capabilities and without requiring `after_chunk`). Allows all matching song modes (`after_episode`, etc.) to run without starvation under continuous prefetch.
- `prefetch_only: true` with the enabled subset of `transcribe` and `audiobook`: one shared slot downloads and normalizes the next eligible batch episode or authorized queued chapter while maintaining its own lease heartbeat. Enabled when either capability is active and not `--once`, either explicitly (`--prefetch` / `WILDSTRING_WORKER_PREFETCH=1` / `--tuning-preference=batch|interactive`) or automatically under `auto`/`bounded` on verified local hardware (`RTX 5060 Laptop + moss-hf/hf bf16`) or after sufficient local `transcribe` samples (`>= 2` jobs, `>= 180s` audio) when VRAM is healthy and prefetch is not explicitly disabled (`--no-prefetch` / `WILDSTRING_WORKER_PREFETCH=0`). Pausing prefetch at a safe boundary only stops new prefetch claims without dropping an already-claimed lease; before launching inference on a prefetched job, the worker sends a `progress` check to confirm the lease is still active and discards cancelled/revoked jobs without running inference.

A standalone lightweight NAS voiceprint container advertises `"job_types": ["voiceprint_only"]`, `"engines": []`, and `"voiceprint_backends": ["campplus-onnx"]`, so the server never dispatches heavy ASR jobs to it.

Responses:
- `204 No Content` (or `200` with `{"job": null}`): queue is empty.
- `200 OK`:
```json
{
  "job_id": "job_01J...",
  "episode_id": "ep_01J...",
  "job_type": "transcribe",
  "extract_voiceprints": true,
  "audio_fetch_mode": "source_first",
  "source_audio_url": "https://cdn.example.com/episodes/407.mp3",
  "nas_audio_url": "/api/v1/podcasts/transcription-jobs/job_01J.../audio?compact=1",
  "audio_sha256": "a3c9...optional_canonical_original_file_sha256...",
  "audio_duration_sec": 6002.9,
  "language": "zh",
  "hotwords": ["徐涛", "吴承瀚", "雅娴", "光遗传学"],
  "chunk_target_sec": null,
  "lease_sec": 600,
  "prompt": null,
  "extra_options": {},
  "input_segments": []
}
```

Dual-source audio & DAI integrity rules:
- `audio_fetch_mode`: `"source_first"` (default) or `"nas_only"`.
- `audio_sha256` (single optional field): always refers to the **canonical original episode audio file** archived on NAS (omitted when NAS has not archived the episode locally).
- In `"source_first"`, the worker downloads directly from `source_audio_url` (RSS `<enclosure>` URL validated by WildString `validate_remote_url`), consuming **zero NAS upload bandwidth**:
  - If `audio_sha256` is present and the downloaded file's SHA-256 does not match (e.g. dynamic ad insertion / DAI or CDN re-upload), the worker discards it and **automatically falls back to `nas_audio_url`** so transcript timestamps stay 100% aligned with the archived episode played by WildString clients.
  - If `audio_sha256` is absent but `audio_duration_sec` and `nas_audio_url` are provided, a duration drift beyond `max(5s, 5%)` also triggers automatic NAS fallback.
- In `"nas_only"` (or when `source_audio_url` is `null`), the worker downloads directly from `nas_audio_url`. When `X-Wildstring-Audio-Mode: compact` (16 kHz Opus transcode of the canonical file), raw file `audio_sha256` checking is skipped; when `X-Wildstring-Audio-Mode: original`, `audio_sha256` is verified if provided.
- For `job_type: "voiceprint_only"`, `input_segments` carries pre-transcribed diarized segments (`[{start, end, speaker, text, chunk?, cluster_id?}]`) and the worker returns only voiceprint `cluster_embeddings` and `cue_seeds` over those segments.

### 3.2 Job-Scoped Compact Audio Fallback

`GET /api/v1/podcasts/transcription-jobs/{job_id}/audio?compact=1`

- Authenticated by the worker bearer token and verified against an active, non-expired lease for `job_id`.
- `compact=1` (default when worker advertises `prefer_compact_nas_audio: true`): when the episode is cached locally and `ffmpeg` has `libopus` support, NAS transcodes to **16 kHz mono 32 kbps Ogg/Opus** (`Content-Type: audio/ogg`, ~22 MB per 100-minute episode, saving 75%–85% NAS upload bandwidth).
- If `compact=0`, `ffmpeg`/`libopus` is unavailable, or the episode is not cached locally, the server streams the original audio untouched (`X-Wildstring-Audio-Mode: original`).
- Server sets response header `X-Wildstring-Audio-Mode: compact | original` so the worker can report accurate `metrics.audio_source` (`nas_compact` vs `nas_original`).
- Reading a cached NAS file holds a `podcast_resource_leases` lease until transfer completes so cleanup cannot delete it mid-stream. If the episode is not cached locally, NAS proxies via its configured outbound network policy (`X-Wildstring-Audio-Mode: original`).

### 3.3 Progress & Lease Renewal Heartbeat

`POST /api/v1/podcasts/transcription-jobs/{job_id}/progress`

Request:
```json
{
  "worker_name": "company-pc",
  "stage": "transcribing",
  "chunk": 3,
  "total_chunks": 11,
  "elapsed_sec": 124.5,
  "telemetry": {
    "gpu": {
      "name": "NVIDIA GeForce RTX 5060 Laptop GPU",
      "utilization_pct": 95,
      "used_mib": 4120,
      "total_mib": 8151,
      "temperature_c": 64
    },
    "models_loaded": true,
    "active_job_id": "job_01J...",
    "version": "0.1.6",
    "tuning": {
      "mode": "bounded",
      "source": "env",
      "preference": "auto",
      "strategy": "interactive",
      "prefetch": true,
      "idle_unload_sec": 120.0,
      "chunk_target_sec": 180.0,
      "vocal_cache_enabled": true,
      "vram_limit_mib": 6144,
      "wait_limit_sec": 60.0
    }
  }
}
```

`stage` values: `"downloading"`, `"chunking"`, `"transcribing"`, `"voiceprint"`, `"separating"`, `"aligning"`, `"embedding"`, `"synthesizing"`, `"translating"`.

Responses:
- `200 OK`: `{"ok": true, "cancelled": false, "priority_pending": false, "lease_expires_at": "2026-12-16T08:10:00Z"}`
  - When `priority_pending` is `true` and the node advertised `after_chunk: true`, at the next safe podcast chunk boundary the worker keeps the podcast lease heartbeat alive, calls `claim` with `priority_only: true` and `job_types: ["lyrics_align"]`, unloads MOSS if a song is claimed (`200`), executes 1 song, unloads lyrics models, and resumes the podcast from the next chunk (or resumes immediately on `204`).
- `200 OK` with `{"cancelled": true}` **or** `409 Conflict` (`job_cancelled` / `job_lease_lost`): the worker immediately aborts remaining chunks, releases GPU/MPS memory, and does **not** call `/complete` or `/fail`.
- `426 Upgrade Required`: fatal protocol mismatch; aborts immediately.

### 3.4 Complete Job

`POST /api/v1/podcasts/transcription-jobs/{job_id}/complete`

Headers include `Idempotency-Key: {job_id}:complete:{worker_name}`. For both `/complete` and `/fail`, the worker percent-encodes non-ASCII names as UTF-8 in the header and retains the original name in JSON. Workers retry transient network errors and HTTP `429`/`5xx` with exponential backoff. A job-scoped HTTP `403` or `409` aborts the job without calling `/fail`.

`cluster_embeddings` (`{}`) and `cue_seeds` (`[]`) are **optional** and may be empty when `extract_voiceprints` is `false` or when transcripts come from a cloud ASR provider without speaker embeddings. For `job_type: "voiceprint_only"`, `transcription_model` is `null`.

Request:
```json
{
  "protocol_version": 1,
  "job_type": "transcribe",
  "worker_name": "company-pc",
  "transcription_model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
  "embedding_model": "campplus-zh-cn-192",
  "segments": [
    {
      "start": 5.36,
      "end": 20.85,
      "speaker": "S03",
      "text": "嗨大家好，我是徐涛。...",
      "chunk": 0,
      "cluster_id": "0:S03",
      "confidence": 0.96
    }
  ],
  "cluster_embeddings": {
    "0:S03": {
      "cluster_id": "0:S03",
      "chunk": 0,
      "speaker": "S03",
      "n": 6,
      "duration": 60.0,
      "embedding": [-0.009965, 0.037309],
      "embedding_model": "campplus-zh-cn-192"
    }
  },
  "cue_seeds": [
    {
      "name": "徐涛",
      "kind": "self",
      "start": 5.36,
      "end": 20.85,
      "chunk": 0,
      "speaker": "S03",
      "cluster_id": "0:S03",
      "text": "嗨大家好，我是徐涛。...",
      "embedding": [-0.009965, 0.037309],
      "embedding_model": "campplus-zh-cn-192"
    }
  ],
  "metrics": {
    "audio_duration_sec": 6002.879,
    "total_chunks": 11,
    "elapsed_sec": 464.0,
    "realtime_factor": 12.94,
    "backend": "moss-hf",
    "device": "cuda:0",
    "dtype": "bfloat16",
    "transcription_model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
    "embedding_model": "campplus-zh-cn-192",
    "embedding_dim": 192,
    "audio_source": "rss_direct",
    "downloaded_bytes": 96421888,
    "audio_sha256": "a3c9...sha256_when_original_else_null...",
    "peak_vram_mib": 4890,
    "chunk_metrics": [
      {
        "index": 0,
        "duration_sec": 540.0,
        "wall_sec": 38.2,
        "prompt_tokens": 120,
        "generated_tokens": 2150,
        "max_new_tokens": 8072,
        "segment_count": 64,
        "retry_count": 0,
        "anomaly_reason": null
      }
    ],
    "stage_seconds": {
      "download": 4.1,
      "preprocess": 2.3,
      "model_load": 1.2,
      "inference": 420.5,
      "chunk_retries": 0.0,
      "voiceprint": 3.4
    }
  }
}
```

### 3.5 Fail Job

`POST /api/v1/podcasts/transcription-jobs/{job_id}/fail`

Headers include `Idempotency-Key: {job_id}:fail:{worker_name}`.

Request:
```json
{
  "worker_name": "company-pc",
  "error_code": "audio_download_failed",
  "error": "Unable to download audio for job ...",
  "retryable": true
}
```

Standard `error_code` values include `audio_download_failed`, `audio_checksum_mismatch`, `audio_decode_failed`, `unsupported_job_type`, `missing_input_segments`, `missing_voiceprint_backend`, `missing_lyrics_text`, `invalid_lyrics_line_ids`, `invalid_text_embed_job`, `invalid_ebook_tts_job`, `invalid_ebook_translate_job`, `network_error`, `upload_failed`, `inference_oom`, `lease_expired`, `episode_not_found` and `worker_internal_error`.

### 3.6 `lyrics_align` Job Type

Full installations enable lyrics alignment by default. In `auto` mode, the CLI checks optional modules before advertising the capability. Explicit job lists override the default. The server still requires a library grant. Workers with alignment enabled advertise `"lyrics_align"` in `capabilities.job_types` (plus `capabilities.lyrics_align = true`, `lyrics_aligner`, `lyrics_separator`, and `after_chunk: true` when paired with `transcribe`).

Claim payload fields for `job_type = "lyrics_align"`:
- `track_id` (required; fallback `episode_id`): target track identifier.
- `audio_fetch_mode`: `"nas_only"` with `nas_audio_url` (song audio stream).
- `lyrics_text` (required): pure sung lyrics per line (or millisecond-timed LRC per line in `calibrate` mode).
- `lyrics_line_ids`: `string[]` (strict 1:1 line IDs). When provided, the server has already stripped non-sung credits and translations; the worker **strictly preserves** exact line count, input order, verbatim text, identical-timestamp lines (in `calibrate` mode), and repeated choruses without metadata filtering, re-sorting, or translation guessing. Count mismatch fails non-retryably with `error_code = "invalid_lyrics_line_ids"`.
- `lyrics_mode`: `"align"` (default) or `"calibrate"`.
- `lyrics_bilingual_interleaved`: `bool` (optional, default `false`, ignored when `lyrics_line_ids` is set).
- `lyrics_lead_ms`: `int` (optional visual lead-in offset in ms, default `0`).
- `track_title` / `track_artists`: optional metadata hints (used only when `lyrics_line_ids` is absent).

Complete payload sets `job_type = "lyrics_align"` and includes `lyrics_result`:
- `bundle`: WildString `wildstring.sidecar.lyrics.v1` JSON object (`lines[].time_ms`, `end_ms`, `words[]`, optional `layers.translation`). When `lyrics_line_ids` was provided, `bundle.lines` has exact 1:1 correspondence in order with `lyrics_line_ids`.
- `lrc` / `enhanced_lrc`: standard and word-timed LRC strings.
- `line_diagnostics`: per-line `line_id` (matching `lyrics_line_ids` and `bundle.lines` 1:1), `confidence` (`0..1`), `low_confidence` flag, and `old_time_ms` / `offset_ms` diff.
- `calibration`: when input had timestamps, reports `median_offset_ms`, `offset_iqr_ms`, `within_150ms_ratio`, `is_uniform_offset`, and `recommended_strategy` (`"global_offset"` vs `"realign"`).
- `metrics`: vocal separation & forced-alignment latency, `vocal_cache_hit`, `stage_seconds` (`download`, `separating`, `aligning`), and VRAM telemetry.

### 3.7 有声书章节

节点在 `capabilities.job_types` 中独立声明 `audiobook`（有声书章节）和 `transcribe`（播客单集），可任意组合。声纹补提取和歌词校准各有独立类型。内容模式由服务端下发，评书按单人演播展示，不改变领取范围。服务端需独立授予书库访问权限。章节任务仍为 `transcribe`，以 `book_id` 与从零开始的 `chapter_index` 指定目标，省略 `episode_id`。限 `nas_only`，只从任务音频入口下载本章，`extract_voiceprints=false`。时间码以章首为零，结果按原任务 ID 提交。节点无需接触电子书正文。

整卡型号、显存总量、占用等仅来自驱动的 nvidia-smi 采样。采样过期则省略对应值，禁止使用 CUDA 可见容量填补。PyTorch 仅上报进程分配、预留及峰值。

播客和章节都可以在 `transcribe` 任务顶层下发 `hotwords: string[]`。MOSS 在每个分片的提示词末尾追加热词，按下发顺序去掉首尾空白、空词和重复项，最多保留 80 个。Show Notes 词表由服务端生成。

### 3.8 `text_embed` 文本向量

沿用 v1 的鉴权、任务路径、租约和幂等键。普通 `claim` 的 `capabilities` 见 §3.1。服务端按本次 `job_types` 分配任务，只有包含 `text_embed` 时才可派发文本任务。节点启用此能力时同时声明 `text_embed: true`、`embedding_model`（完整仓库 ID）与 `embedding_dim`（整数）。`voiceprint_model` 仍专指声纹。仅处理文本的节点上报 `job_types: ["text_embed"]`、`engines: []` 和 `voiceprint: false`。

WildString v0.13.0 只接受 `Qwen/Qwen3-Embedding-0.6B` 和 1024 维。交互查询最多等待 2.75 秒，超时后服务端会删除查询任务。专用文本节点可设 `--poll-interval 1` 缩短空闲轮询间隔，模型冷启动或排队仍可能导致超时。

**领取响应**可以直接返回下例，也可以包装在 `{"job": ...}` 中。无需音频、`episode_id` 或 `track_id`。

```json
{
  "job_id": "embed-42",
  "job_type": "text_embed",
  "lease_sec": 600,
  "items": [
    {"id": "q-1", "purpose": "query", "instruction": "查找回答问题的播客片段", "text": "什么是光遗传学？"},
    {"id": "seg-9", "purpose": "document", "text": "光遗传学用光控制神经元的活动。"}
  ]
}
```

- `items` 是非空数组。每项的 `id` 和 `text` 均为非空白字符串，`id` 在任务内唯一。缺少或非法的条目以 `invalid_text_embed_job` 报告失败，`retryable=false`。
- `purpose` 必填。按 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B#transformers-usage)，`query` 编码 `Instruct: <instruction>\nQuery:<text>`（中间是真实换行）。可选字符串 `instruction` 缺省、为 `null` 或空串时使用 `Given a web search query, retrieve relevant passages that answer the query`。设为 `document` 时编码原文，忽略指令。每条输入含提示词最多保留 8192 个 token，取最后一个有效 token 的隐藏状态。
- 默认每批 8 条，可用 `--embed-batch-size` 调整。进度阶段为 `embedding`，`chunk` 从 0 到已完成批数，`total_chunks` 为总批数。加载和推理期间后台心跳持续续租。取消或丢失租约后，当前推理返回即停止，丢弃部分结果。

**提交请求**发送到 `POST /api/v1/podcasts/transcription-jobs/embed-42/complete`。下例只展示每个向量的前两个分量。

```json
{
  "protocol_version": 1,
  "job_type": "text_embed",
  "worker_name": "company-pc",
  "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
  "embedding_dim": 1024,
  "vectors": [
    {"id": "q-1", "embedding": [0.013, -0.027]},
    {"id": "seg-9", "embedding": [0.008, 0.031]}
  ],
  "metrics": {"elapsed_sec": 0.37, "item_count": 2, "peak_vram_mib": 1650}
}
```

`vectors` 与输入逐项同序，原样返回 `id`。每个 `embedding` 是完整的 1024 维 JSON 数字数组，按 float32 做 L2 归一化。服务端可按 `job_id` 和条目 `id` 回填 pgvector 的 `vector(1024)`，只在相同模型与维度内做余弦检索。文本结果不含原文、音频字段或声纹。耗时 `elapsed_sec` 包含按需加载、编码和进度请求，不含上传。`item_count` 为向量条数，`peak_vram_mib` 为任务期间 PyTorch 的 CUDA 峰值分配量（MiB），CPU 与 MPS 为 `null`。

### 3.9 `ebook_tts` 电子书段落朗读

WildString v0.14.0 起，读者和节点都需要目标书库的授权。朗读和翻译可分别部署。以下是同时启用两项能力的常规 `POST /api/v1/podcasts/transcription-jobs/claim` 请求示例。只开一项时，移除另一项的任务类型、布尔标志及模型字段。

```json
{
  "protocol_version": 1,
  "worker_name": "company-pc",
  "wait_sec": 25,
  "capabilities": {
    "job_types": ["ebook_tts", "ebook_translate"],
    "ebook_tts": true,
    "tts_model": "Zyphra/ZONOS3-Mini",
    "ebook_translate": true,
    "translation_model": "tencent/Hy-MT3-1.8B"
  }
}
```

两种模型 ID 去首尾空白后必须为 1–256 个 UTF-8 字节且不含 NUL。服务端按模型精确派单。`wait_sec` 取 0–25，沿用原有长轮询。三种临时领取 `priority_only`、`prefetch_only`、`before_prefetch` 均不得声明电子书任务，否则服务端返回 422。

**领取响应**

```json
{
  "job_id": "cj_1",
  "job_type": "ebook_tts",
  "lease_sec": 600,
  "text": "那晚桥上的雾很浓，don’t look back——他对自己说……",
  "voice_id": "warm_narrator",
  "tts_model": "Zyphra/ZONOS3-Mini"
}
```

`text` 是服务端清洗后的单个非空段落，无需下载音频。无效载荷（包括未知音色、空正文、缺失或不匹配的模型）走同任务 `/fail`，传 `error_code="invalid_ebook_tts_job"` 和 `retryable=false`。有效任务以 `stage="synthesizing"` 发送 `/progress` 并定期续租，使用 §3.3 的非阻塞顶层 `telemetry`。

**标准声纹**共 12 款。Worker v0.1.5 只接受原有 8 款 Zyphra 音色。派发新增的 4 款中文音色前，需先升级所有可能领取该模型任务的朗读节点。协议版本和任务字段保持不变。

| `voice_id` | 来源与音色 | 声纹文件 |
| --- | --- | --- |
| `zh_male_1` | CSEMOTIONS · `male005` · 文学男声 | `zh_male_1.npy` |
| `zh_male_2` | CSEMOTIONS · `male004` · 播报男声 | `zh_male_2.npy` |
| `zh_female_1` | CSEMOTIONS · `female005` · 文学女声 | `zh_female_1.npy` |
| `zh_female_2` | CSEMOTIONS · `female004` · 播报女声 | `zh_female_2.npy` |
| `warm_narrator` | Zyphra | `Mandarin Chinese/Haoran_zh-energetic_M_1.embedding.npy` |
| `calm_narrator` | Zyphra | `English/Rupert_en-British_M_1.embedding.npy` |
| `bright_narrator` | Zyphra | `Mandarin Chinese/Meilin_zh-energetic_F_1.embedding.npy` |
| `deep_narrator` | Zyphra | `English/Wyatt_en-American_M_1.embedding.npy` |
| `gentle_storyteller` | Zyphra | `English/Savannah_en-American_F_1.embedding.npy` |
| `lively_storyteller` | Zyphra | `English/Jett_en-energetic_M_1.embedding.npy` |
| `clear_reader` | Zyphra | `English/Imogen_en-British_F_1.embedding.npy` |
| `soft_reader` | Zyphra | `English/Willow_en-asrm_F_1.embedding.npy` |

节点先查找 GGUF 目录下的 `voices/<voice_id>.npy`。同名本地文件可覆盖任一标准声纹。没有覆盖文件时，按表中来源读取。

- 4 款中文声纹随 Worker 包内置于 `wildstring_transcribe/voices/`，使用 [ATH-MaaS/CSEMOTIONS](https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS)（Apache-2.0）录音提取，无需另行下载声纹。来源提交和说话人编号见[第三方声明](../src/wildstring_transcribe/voices/NOTICE.txt)。
- 8 款 Zyphra 声纹的路径相对 [ZONOS3-Mini 固定版本的 gguf/voices](https://huggingface.co/Zyphra/ZONOS3-Mini/tree/8843977b1f3340c2bd8d7082692809ad5189e33c/gguf/voices)。使用模型仓库时按需下载，离线部署时需预置所选文件。

每份声纹是 896 字节的 NPY，含 128 字节文件头和 192 个小端 float32 值。自定义声纹应使用独立模型 ID，并在所有同模型节点和客户端同步。覆盖文件不会扩展协议接受的 `voice_id` 范围。

**完成请求**带 `Idempotency-Key: cj_1:complete:company-pc`。以下 Base64 已截短，仅示意字段。

```json
{
  "protocol_version": 1,
  "job_type": "ebook_tts",
  "worker_name": "company-pc",
  "tts_model": "Zyphra/ZONOS3-Mini",
  "format": "opus",
  "duration_ms": 4820,
  "audio_base64": "T2dnUwAC...",
  "metrics": {"elapsed_sec": 0.42, "peak_vram_mib": 1480}
}
```

长段落优先在句末、分号或换行处切分，保留 `don’t`、`——` 和 `……`。ZONOS3 使用 `seed=1`、`speaking_rate=14`（字节/秒）、`loudness=-18`（LUFS）、`fmax=18000`（Hz）。拼接时淡入淡出，按原速合成，客户端控制播放速度。

`duration_ms` 为含停顿的正整数毫秒数。`audio_base64` 用标准 Base64，解码后最多 16 MiB。超限时跳过上传，向 `/fail` 上报 `upload_failed` 和 `retryable=false`。默认 `opus` 至少 28 字节，以 `OggS\x00` 开头，`audio[26] > 0`，首包在偏移 `27 + audio[26]` 处以 `OpusHead` 开头。无可用 FFmpeg/libopus 时回退 `wav`，至少 44 字节，偏移 0 为 `RIFF`、偏移 8 为 `WAVE`。

### 3.10 `ebook_translate` 电子书段落互译

按 §3.9 声明 `ebook_translate` 和 `translation_model`。服务端下发一段正文和目标语言。

```json
{
  "job_id": "cj_2",
  "job_type": "ebook_translate",
  "lease_sec": 600,
  "text": "Project Hail Mary launched before dawn.",
  "target_lang": "zh-CN",
  "translation_model": "tencent/Hy-MT3-1.8B"
}
```

`target_lang` 只接受 `zh-CN` 或 `en`。正文、目标语言或模型缺失或非法时，向 `/fail` 上报 `invalid_ebook_translate_job` 和 `retryable=false`。本地推理时，若套用对话模板后的输入已占满 Worker 的 8192 token 预算，也按无效输入处理。有效任务通过 `/progress` 以 `stage="translating"` 续租，附非阻塞 `telemetry`。完成时返回原模型 ID 和纯译文，去掉首尾空白、思考块、附加引号、说明与寒暄。空译文和含 NUL 的译文不得提交。

```json
{
  "protocol_version": 1,
  "job_type": "ebook_translate",
  "worker_name": "company-pc",
  "translation_model": "tencent/Hy-MT3-1.8B",
  "translation": "「圣母计划」在黎明前发射升空。",
  "metrics": {"elapsed_sec": 0.28, "peak_vram_mib": 1520}
}
```

**两类任务的提交与撤权**均沿用 §3.4 的 `/complete` 与 `Idempotency-Key: {job_id}:complete:{worker_name}`。网络重试复用原请求体和键。服务端在领取、续租和完成时复核读者与节点授权、书籍版本及段落 SHA-256。收到任务级 403（`book_access_revoked`、`worker_not_authorized`）、409（`ebook_paragraph_changed`、`job_lease_lost`、`job_cancelled_or_lease_lost`）或取消指示时，停止处理并丢弃结果，不再发送或重试 `/complete` 和 `/fail`，继续领取下一任务。全局鉴权错误按 §2 处理。`peak_vram_mib` 仅反映 Worker 进程中 PyTorch 的 CUDA 峰值，无法测量时为 `null`。正文和译文不进入遥测、状态页或错误详情。

感谢 [kyoro1123/baybook](https://github.com/kyoro1123/baybook)（[GPL-3.0](https://github.com/kyoro1123/baybook/blob/main/LICENSE)）为 ZONOS3-Mini / Hy-MT3 1.8B 端云协同朗读、标点清洗和自然停顿处理提供的启发。

## 4. WildString Local `segments.json` Compatibility

For offline playback (`wildstring-transcribe local`), `<out_dir>/segments.json` strictly conforms to the schema read by WildString Web (`podcast-transcript.tsx`) and Android (`PodcastTranscript.kt`):

```json
[
  {
    "start": 5.36,
    "end": 20.85,
    "speaker": "徐涛",
    "text": "嗨大家好，我是徐涛。..."
  }
]
```

Invariants enforced by `validate_player_segments`:
- Non-empty JSON array sorted ascending by `start`.
- Every element has finite `start >= 0`, `end > start`, string `speaker`, and non-empty trimmed `text`.
