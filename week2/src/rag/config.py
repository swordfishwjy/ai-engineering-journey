from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"  # docker-compose.yml
    embed_model: str = "BAAI/bge-small-en-v1.5"
    # bge-v1.5 is asymmetric: short queries embed closer to their passages with this instruction.
    query_prefix: str = "Represent this sentence for searching relevant passages: "


@lru_cache
def get_settings() -> Settings:
    return Settings()
