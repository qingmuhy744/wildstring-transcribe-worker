# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.6] - 2027-01-02

- Bundle four Mandarin voices from ATH-MaaS/CSEMOTIONS (`zh_male_1`, `zh_male_2`, `zh_female_1`, `zh_female_2`) for `ebook_tts`. Worker Protocol v1 now accepts 12 standard voice IDs. Local files can override any of them.

## [0.1.5] - 2027-01-01

- Add opt-in `ebook_tts` (ZONOS3-0.1B narration with 8 voice presets, `--zonos3-timeout-sec` default `120s`, and pinned ModelScope revision + GGUF SHA-256 verification) and `ebook_translate` (Hy-MT3 translation) capabilities to Worker Protocol v1 for WildString `v0.14.0+`.
- Add automatic `422 invalid_worker_job_types` downgrade fallback so nodes configured with explicit `ebook_tts` or `ebook_translate` keep claiming supported job types against older servers without stalling transcription.

## [0.1.4] - 2027-01-01

- Add batched `text_embed` capability to Worker Protocol v1 using `Qwen/Qwen3-Embedding-0.6B` (1024-dim L2-normalized float32 embeddings, optional query instruction, chunked batching with lease renewal, cancellation, and idle unload; reuses the existing `hf` extra), and pass bounded `wait_sec` (`<= 25s`) on idle `/claim` long-polling for instant query wakeup on WildString `v0.13.0+` while remaining compatible with older servers.
- Add offline handwriting recognition evaluation script `scripts/eval_handwriting_ocr.py` comparing local `PP-OCRv5_mobile_rec` (or injected backends / `--dry-run`) against a stored baseline without modifying Worker base dependencies.

## [0.1.3] - 2026-12-19

- Fix missing lyrics alignment dependencies when starting `worker` or `worker-once` from Paseo. Both launchers now install the same extras as the full Make setup. Explicit job filters and library permissions still apply. The voiceprint-only launcher, scheduling and Worker Protocol v1 are unchanged.

## [0.1.2] - 2026-12-19

- Include authorized audiobook chapters in single-slot prefetch on audiobook-only and mixed workers. Use with WildString v0.9.1-rc.1. Batch podcasts share the slot. Lyrics alignment and voiceprint jobs retain their scheduling policies.

## [0.1.1] - 2026-12-18

- Workers can independently opt in to `audiobook` to process individual audiobook chapters from WildString v0.9.1-alpha.9. Grant book libraries separately. The server sends only the chapter audio. Voiceprints are disabled for this task.
- GPU identity and total memory now use driver readings consistently. PyTorch reports process memory separately.
- Full worker installations now accept lyrics alignment by default alongside transcription and voiceprints. Explicit job lists and library permissions remain in effect.

## [0.1.0] - 2026-12-17

### Added

- Lyrics alignment with stable line identifiers, repeat-safe timing candidates, optional Demucs vocal separation and a bounded stem cache.
- Chunk-level retries and checkpoints, one-slot prefetch, automatic or explicit tuning preferences, and a local status view.
- CAM++ ONNX voiceprints by default, with optional WeSpeaker and ECAPA backends. Compatible with WildString v0.9.1-alpha.6 and v0.9.1-alpha.7.
- Initial cross-platform podcast transcription & voiceprint worker (`wildstring-transcribe` / `mtd-worker`) supporting `local`, `worker`, and `check` modes.
- Pluggable `TranscriptionEngine` registry (`moss-hf`, `moss-vllm` with `--backend` alias) and `VoiceprintBackend` (`ecapa`) decoupled from the invariant Worker Protocol v1 submission schema.
- FFmpeg 16 kHz normalization and silence-aware chunk planning, streaming `[start][Sxx]text[end]` parser, seam overlap deduplication, and `json`/`srt`/`txt` exporters.
- `MossHFBackend` (CUDA / Apple Silicon MPS / CPU) and `MossVllmBackend` (OpenAI-compatible `/v1/audio/transcriptions`), plus `EcapaExtractor` (`LocalStrategy.COPY`) with cue seed detection.
- Worker Protocol v1 specification (`docs/worker-protocol-v1.md`) with strict same-origin token isolation, HTTP `426` enforcement, chunk-boundary/before-prefetch scheduling, whitelisted telemetry, and WildString player-compatible `segments.json` validation.
