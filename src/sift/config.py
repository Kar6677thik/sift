"""Runtime configuration: the only place settings are read from the environment."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings for every entrypoint; each field maps to a ``SIFT_*`` env var."""

    model_config = SettingsConfigDict(env_prefix="SIFT_", env_file=".env", extra="ignore")

    log_json: bool = False
    log_level: str = "INFO"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    artifacts_dir: Path = Path("artifacts")
    data_dir: Path = Path("data")
    seed: int = 1234
