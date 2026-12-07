"""Composition root: the only module that constructs concrete adapters (ADR-0001)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sift.adapters.artifact_store import FileArtifactStore
from sift.adapters.bm25 import Bm25Retriever
from sift.adapters.cross_encoder import CrossEncoderScorer
from sift.adapters.esci import PreparedDataset
from sift.adapters.faiss_index import FaissIndex, IndexSpec
from sift.adapters.st_encoder import BGE_QUERY_PREFIX, SentenceTransformerEncoder

if TYPE_CHECKING:
    from pathlib import Path

QUERY_PREFIXES = {"bge": BGE_QUERY_PREFIX, "": ""}


def _device() -> str:
    """``cuda`` when a GPU is visible, else ``cpu``."""
    import torch  # noqa: PLC0415 - keep torch off the import path of light commands

    return "cuda" if torch.cuda.is_available() else "cpu"


def device() -> str:
    """``cuda`` when a GPU is visible, else ``cpu``."""
    return _device()


def artifact_store(root: Path) -> FileArtifactStore:
    """The artifact store rooted at ``root``."""
    return FileArtifactStore(root)


def dataset(store: FileArtifactStore, digest: str) -> PreparedDataset:
    """A prepared dataset artifact (hash-verified)."""
    store.verify("dataset", digest)
    return PreparedDataset(store.path("dataset", digest))


def query_prefix(name: str) -> str:
    """Resolve a named instruction prefix (``bge``) or pass a literal one through."""
    return QUERY_PREFIXES.get(name, name)


def encoder(
    model: str, *, query_prefix: str, batch_size: int, fp16: bool = False
) -> SentenceTransformerEncoder:
    """A sentence-transformers two-tower encoder on the best available device."""
    dev = device()
    return SentenceTransformerEncoder.load(
        model,
        device=dev,
        query_prefix=QUERY_PREFIXES.get(query_prefix, query_prefix),
        batch_size=batch_size,
        fp16=fp16 and dev == "cuda",
    )


def bm25(documents: list[str]) -> Bm25Retriever:
    """A freshly built BM25 index."""
    return Bm25Retriever.build(documents)


def vector_index(spec: IndexSpec, dim: int) -> FaissIndex:
    """An empty FAISS index."""
    return FaissIndex.create(spec, dim)


def cross_encoder(
    model: str, *, batch_size: int, max_length: int, fp16: bool = False
) -> CrossEncoderScorer:
    """An offline cross-encoder scorer (FP16 only on a GPU)."""
    dev = device()
    return CrossEncoderScorer(
        model, device=dev, batch_size=batch_size, max_length=max_length, fp16=fp16 and dev == "cuda"
    )

