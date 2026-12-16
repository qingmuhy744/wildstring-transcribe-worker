# Lightweight standalone CPU worker image (NAS voiceprint_only or remote vLLM mode)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_DEV=1 \
    UV_LINK_MODE=copy \
    WILDSTRING_TRANSCRIBE_CACHE_DIR=/data/models

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

RUN uv sync --frozen --no-dev --extra voiceprint-onnx \
    && useradd --create-home --uid 10001 worker \
    && mkdir -p /data/models \
    && chown -R worker:worker /data/models

USER worker
ENV PATH="/app/.venv/bin:${PATH}"

VOLUME ["/data/models"]
ENTRYPOINT ["wildstring-transcribe"]
CMD ["worker", "--job-types", "voiceprint_only", "--voiceprint-backend", "campplus-onnx"]
