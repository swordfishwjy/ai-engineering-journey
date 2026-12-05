# Phase 1 of two-phase dependencies: built WITH network, from trusted inputs only (pinned versions).
# Phase 2 (run_in_sandbox) runs LLM-written code from this image WITHOUT network.
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /bin/uv
RUN uv pip install --system --no-cache pytest==9.2.0
