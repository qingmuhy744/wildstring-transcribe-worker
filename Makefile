SHELL := /bin/bash
.DEFAULT_GOAL := help

UV ?= uv
PYTHON ?= python3
PYTEST_ARGS ?=
export UV_CACHE_DIR ?= $(CURDIR)/.cache/uv
export PRE_COMMIT_HOME ?= $(CURDIR)/.cache/pre-commit
RUN = $(UV) run --frozen

.PHONY: help setup sync check hooks-check lint format format-check security test clean

help: ## Show available commands
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  make %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

sync: ## Install locked dependencies and dev tools
	$(UV) sync --locked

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
