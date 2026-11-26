from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: SecretStr
    default_model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    request_timeout: float = 60.0  # seconds, per attempt
    max_retries: int = 3
    retry_base_delay: float = 0.5
    retry_max_delay: float = 8.0
    enable_fault_injection: bool = False

    # Exercise 4: context memory
    summary_model: str = "claude-haiku-5-5"
    memory_threshold: int = 2000  # compact when the next request would exceed this many tokens
    memory_keep_turns: int = 4  # newest turns kept verbatim (fewer only if they are huge)
    memory_summary_words: int = 150
    memory_background: bool = False  # True: summarize after replying instead of before
    token_margin: float = 1.3  # tiktoken undercounts Claude; calibrate with count_tokens
    session_db: str | None = None  # SQLite file path; None = in-memory store
    
    # Excerise 5: tool using
    agent_model: str = "claude-haiku-5-5"
    agent_max_steps: int = 6  # model calls per question; the last one is forced to answer in text
    tool_timeout: float = 5.0  # seconds per tool call
    orders_db: str = "data/orders.db"
    policy_dir: str = "data/policies"


@lru_cache
def get_settings() -> Settings:
    return Settings()
