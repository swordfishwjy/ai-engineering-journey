from functools import lru_cache
from typing import Literal
from pydantic import SecretStr

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"  # docker-compose.yml
    embed_model: str = "BAAI/bge-small-en-v1.5"
    # bge-v1.5 is asymmetric: short queries embed closer to their passages with this instruction.
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    
    # Ex4: answering
    anthropic_api_key: SecretStr | None = None  # from .env; only the answer step needs it
    answer_model: str = "claude-sonnet-5-5"
    answer_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    candidates: int = 30  # hybrid -> reranker
    top_k: int = 5  # reranker -> Claude

    # Ex5: corrective RAG (thresholds on the top rerank score: calibrate with `python -m rag.calibrate`)
    gate_high: float = 5.0
    gate_low: float = -3.0
    grader_model: str = "claude-haiku-5-5"


@lru_cache
def get_settings() -> Settings:
    return Settings()
