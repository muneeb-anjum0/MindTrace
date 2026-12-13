from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MINDTRACE_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./data/mindtrace.db"
    model_dirs: list[Path] = Field(default_factory=list)
    worker_max_concurrency: int = Field(default=5, ge=1, le=5)
    llama_server_url: str = "http://127.0.0.1:8080"
    llama_server_binary: Path | None = None
    llama_server_port: int = 8080
    host: str = "127.0.0.1"
    port: int = 8000
    dashboard_port: int = 8501
    gpu_layers: int = -1
    context_size: int = 4096
    output_token_limit: int = 256
    inference_timeout_seconds: float = 120.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
