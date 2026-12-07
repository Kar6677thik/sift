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

    # serving (`sift serve`)
    demo: bool = False  # hashing encoder over deploy/demo/catalogue.csv; no models needed
    demo_catalogue: Path = Path("deploy/demo/catalogue.csv")
    dataset: str | None = None  # dataset artifact digest
    index: str | None = None  # index artifact digest (from `sift index`)
    index_search_param: int = 128  # efSearch / nprobe
    bm25: bool = True
    reranker_model: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_kind: str = "cross-encoder"
    reranker_dtype: str = "fp16"
    rerank_depth: int = 50
    rerank_timeout_ms: int = 500
    encode_timeout_ms: int = 500
    ann_timeout_ms: int = 500
    bm25_timeout_ms: int = 500
    offload_threads: int = Field(default=4, ge=1)  # per pool: dense (encode + ANN) and BM25
    candidates: int = 200
    instance_id: str | None = None  # echoed by /healthz, so a load test can tell servers apart
    trace_console: bool = False  # print finished spans as JSON (no collector in this repo)
