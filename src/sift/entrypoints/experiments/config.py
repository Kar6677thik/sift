"""Experiment configuration: the YAML files in ``experiments/`` that results trace back to."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    fuse: list[str] = Field(default_factory=list)  # run names (rrf)


class RerankConfig(_Strict):
    """Optional second stage applied to the top of some retriever runs."""

    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    depth: int = 100
    apply_to: list[str] = Field(default_factory=list)
    batch_size: int = 128
    max_length: int = 256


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

    @model_validator(mode="after")
    def _unique_names(self) -> RetrievalExperiment:
        """Runs are keyed by retriever name, so a duplicate would silently overwrite one."""
        names = [r.name for r in self.retrievers]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            msg = f"duplicate retriever names: {dupes}"
            raise ValueError(msg)
        return self


def load_yaml(path: Path) -> dict[str, object]:
    """Parse a YAML mapping."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = f"{path} must contain a mapping"
        raise TypeError(msg)
    return data
