# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Initial cross-platform podcast transcription & voiceprint worker (`wildstring-transcribe` / `mtd-worker`) supporting `local`, `worker`, and `check` modes.
- Pluggable `TranscriptionEngine` registry (`moss-hf`, `moss-vllm` with `--backend` alias) and `VoiceprintBackend` (`ecapa`) decoupled from the invariant Worker Protocol v1 submission schema.
- Pure-Python `ffmpeg` 16 kHz normalization and silence-aware chunk planning, streaming `[start][Sxx]text[end]` parser, seam overlap deduplication, and `json`/`srt`/`txt` exporters.
- `MossHFBackend` (CUDA / Apple Silicon MPS / CPU) and `MossVllmBackend` (OpenAI-compatible `/v1/audio/transcriptions`), plus `EcapaExtractor` (`LocalStrategy.COPY`) with cue seed detection.
- Worker Protocol v1 specification (`docs/worker-protocol-v1.md`) with strict same-origin token isolation, HTTP `426` enforcement, chunk-boundary/before-prefetch scheduling, whitelisted telemetry, and WildString player-compatible `segments.json` validation.
