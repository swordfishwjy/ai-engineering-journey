from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class ReviewSettings(BaseSettings):
    """Week 4's own settings (models come from Week 3's `agents.config`). Reads week4/.env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # compose.yaml's Postgres. Port 5433, not 5432: Week 2's pgvector container owns 5432.
    # Not `database_url`: Week 3's Settings inherits that name from Week 2 (the RAG database).
    review_db_url: str = "postgresql://reviewer:reviewer@127.0.0.1:5433/reviewer"


@lru_cache
def get_review_settings() -> ReviewSettings:
    return ReviewSettings()
