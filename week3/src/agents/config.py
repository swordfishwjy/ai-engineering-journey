from functools import lru_cache

from rag.config import Settings as RagSettings


class Settings(RagSettings):
    """Week 2's settings (DB url, models, gate thresholds) + this week's. Reads week3/.env."""

    agent_model: str = "claude-haiku-5-5"  # cheap model for every call this week
    llm_cache: bool = True  # identical requests are served from .cache/llm: re-runs cost $0


@lru_cache
def get_settings() -> Settings:
    return Settings()
