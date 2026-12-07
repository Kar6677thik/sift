"""Experiment configuration: the YAML files in ``experiments/`` that results trace back to."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetConfig(_Strict):
    """Where the raw ESCI files are and how the dev split is carved."""

    raw_dir: Path = Path("data/esci")
    dev_size: int = 1000
    query_limit: int | None = None  # for smoke runs only
    judged_catalogue_only: bool = False  # for smoke runs only


class RetrieverConfig(_Strict):
    """One first-stage retriever."""

    name: str
    kind: Literal["bm25", "dense", "rrf"]
    model: str | None = None  # Hub id or local path (dense)
    query_prefix: str = ""
    seed_group: str | None = None  # runs sharing a group are averaged per query for tests
    fuse: list[str] = Field(default_factory=list)  # run names (rrf)


class RerankConfig(_Strict):
    """Optional second stage applied to the top of some retriever runs."""

    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    depth: int = 100
    apply_to: list[str] = Field(default_factory=list)
    batch_size: int = 128
    max_length: int = 256
    fp16: bool = False


class RetrievalExperiment(_Strict):
    """A retrieval comparison: retrievers, optional rerank, significance tests."""

    name: str
    seed: int = 1234
    splits: list[Literal["dev", "test"]] = Field(default_factory=lambda: ["dev", "test"])  # type: ignore[arg-type]
    k: int = 500
    keep_top: int = 100
    dataset: DatasetConfig = DatasetConfig()
    retrievers: list[RetrieverConfig]
    rerank: RerankConfig | None = None
    metrics: list[str] = Field(default_factory=lambda: ["ndcg@10", "recall@100", "recall@500"])
    resamples: int = 10_000
    encode_batch: int = 256
    encode_fp16: bool = False


def load_yaml(path: Path) -> dict[str, object]:
    """Parse a YAML mapping."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = f"{path} must contain a mapping"
        raise TypeError(msg)
    return data


class FilterConfig(_Strict):
    """False-negative filter for strategy (e)."""

    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Threshold = this quantile of cross-encoder scores of *dev* Exact pairs: a mined
    # "negative" that scores like a typical true positive is probably an unlabelled one.
    positive_quantile: float = 0.5


class TrainConfig(_Strict):
    """Shared hyper-parameters (identical for every strategy)."""

    epochs: int = 1
    batch_size: int = 128
    mini_batch_size: int = 32
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    max_seq_length: int = 256
    fp16: bool = False
    max_pairs: int | None = None  # for smoke runs only


class TrainingExperiment(_Strict):
    """Negative-strategy ablation: train every strategy for every seed, then evaluate."""

    name: str
    seed: int = 1234
    seeds: list[int] = Field(default_factory=lambda: [1, 2, 3])
    base_model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "bge"
    strategies: list[str]
    mine_depth: int = 30
    filter: FilterConfig = FilterConfig()
    train: TrainConfig = TrainConfig()
    evaluation: RetrievalExperiment
    rerank_seeds: list[int] = Field(default_factory=lambda: [1])


class AnnIndexConfig(_Strict):
    """One index family and its query-time sweep."""

    kind: Literal["flat", "hnsw", "ivfpq"]
    hnsw_m: int = 32
    ef_construction: int = 200
    nlist: int = 2048
    pq_m: int = 48
    pq_bits: int = 8
    sweep: list[int] = Field(default_factory=lambda: [0])  # efSearch or nprobe values


class AnnExperiment(_Strict):
    """Recall-vs-QPS sweep for ANN indexes over one embedding model's catalogue vectors."""

    name: str
    seed: int = 1234
    model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "bge"
    encode_fp16: bool = True
    encode_batch: int = 256
    split: Literal["dev", "test"] = "test"
    k: int = 100
    repetitions: int = 3
    latency_queries: int = 1000  # single-query latency sample (1 thread)
    threads: int | None = None  # batch QPS threads; None = all cores
    indexes: list[AnnIndexConfig]
    dataset: DatasetConfig = DatasetConfig()


class BackendConfig(_Strict):
    """Reranker model behind the engine."""

    kind: Literal["cross-encoder", "yes-no-llm", "onnx-cross-encoder"] = "cross-encoder"
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    dtype: Literal["fp32", "fp16", "int8"] = "fp32"
    max_length: int = 256
    device: Literal["auto", "cpu"] = "auto"


class EngineConfig(_Strict):
    """One ablation row: engine toggles plus an optional backend override."""

    name: str
    options: dict[str, float | int | bool] = Field(default_factory=dict)
    backend: BackendConfig | None = None
    text: Literal["full", "title", "truncate", "extractive", "llm-summary"] = "full"


class LatencyPoint(_Strict):
    """Open-loop rate = ``load`` × the measured request throughput of ``ref``.

    ``ref`` is a config name, or ``best`` for the highest-throughput config.
    """

    ref: str
    load: float


class ServingExperiment(_Strict):
    """Serving ablation: throughput, latency at fixed open-loop rates, GC pauses, quality."""

    name: str
    seed: int = 1234
    backend: BackendConfig = BackendConfig()
    split: Literal["dev", "test"] = "dev"
    queries: int = 1000
    max_docs: int = 64  # cap per request (ESCI judged pools are 1-~40 items)
    concurrency: int = 16
    repetitions: int = 3
    warmup_requests: int = 20
    latency_points: list[LatencyPoint] = Field(default_factory=list)
    latency_duration_s: float = 30.0
    quality_tolerance: float = 0.005
    hourly_cost_usd: float = 0.0
    hourly_cost_source: str = ""
    summariser: str = "Qwen/Qwen2.5-0.5B-Instruct"
    configs: list[EngineConfig]
