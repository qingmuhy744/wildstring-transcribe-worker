SHELL := /bin/bash
.DEFAULT_GOAL := help

UV ?= uv
PYTHON ?= python3
PYTEST_ARGS ?=
STATUS_HOST ?=
STATUS_PORT ?= 8765
STATUS_ARGS = $(if $(STATUS_HOST),--status-host $(STATUS_HOST)) $(if $(STATUS_PORT),--status-port $(STATUS_PORT))
export UV_CACHE_DIR ?= $(CURDIR)/.cache/uv
export PRE_COMMIT_HOME ?= $(CURDIR)/.cache/pre-commit
RUN = $(UV) run --frozen

.PHONY: help setup sync sync-gpu sync-lyrics check-env worker worker-once worker-voiceprint check hooks-check lint format format-check security test clean

help: ## Show available commands
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  make %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

sync: ## Install locked dependencies and dev tools
	$(UV) sync --locked

sync-gpu: ## Install full GPU transcription + ONNX voiceprint extras
	$(UV) sync --frozen --extra all

sync-lyrics: ## Install optional lyrics forced-alignment extras (Demucs + torchaudio + pypinyin)
	$(UV) sync --frozen --extra all --extra lyrics-align

check-env: ## Print device, ffmpeg, module, and model cache diagnostics
	$(RUN) wildstring-transcribe check

worker: ## Run GPU worker daemon with local status web UI (override STATUS_HOST/STATUS_PORT)
	$(UV) run --frozen --extra all --extra lyrics-align wildstring-transcribe worker $(STATUS_ARGS)

worker-once: ## Drain at most one queued job and exit
	$(UV) run --frozen --extra all --extra lyrics-align wildstring-transcribe worker --once

worker-voiceprint: ## Run lightweight CPU voiceprint_only worker with status web UI
	$(UV) run --frozen --extra voiceprint-onnx wildstring-transcribe worker --job-types voiceprint_only $(STATUS_ARGS)

setup: sync ## Set up dependencies and install Git hooks
	$(RUN) pre-commit install --install-hooks

hooks-check: ## Run pre-commit hooks across all repository files
	$(RUN) pre-commit run --all-files

check: hooks-check ## Run all static checks (Ruff, Bandit, hygiene hooks)

lint: ## Lint Python without modifying files
	$(RUN) ruff check src tests scripts

format: ## Format Python sources
	$(RUN) ruff format src tests scripts

format-check: ## Check Python formatting without modifying files
	$(RUN) ruff format --check src tests scripts

security: ## Run Bandit security scan
	$(RUN) bandit -r src scripts -ll -c pyproject.toml

test: ## Run unit test suite
	$(RUN) pytest $(PYTEST_ARGS)

clean: ## Clean build and test caches
	rm -rf build/ dist/ *.egg-info/ .pytest_cache/ .ruff_cache/
