"""Ports: the small interfaces use cases depend on (ADR-0001).

Vectors are numpy arrays of shape ``(n, dim)``, float32, L2-normalised by the encoder so inner
product equals cosine similarity.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

Matrix = npt.NDArray[np.float32]
IdMatrix = npt.NDArray[np.int64]


class QueryEncoder(Protocol):
    """Online tower: text queries to vectors."""

    @property
    def dim(self) -> int: ...

    def encode_queries(self, texts: Sequence[str]) -> Matrix: ...


class ItemEncoder(Protocol):
    """Offline tower: item documents to vectors."""

    @property
    def dim(self) -> int: ...

    def encode_items(self, texts: Sequence[str]) -> Matrix: ...


class VectorIndex(Protocol):
    """Top-k inner-product search over row positions ``0..n-1``."""

    @property
    def size(self) -> int: ...

    def add(self, vectors: Matrix) -> None: ...

    def search(self, queries: Matrix, k: int) -> tuple[Matrix, IdMatrix]:
        """Return ``(scores, positions)``; missing results have position -1."""
        ...

    def memory_bytes(self) -> int: ...

    def save(self, path: Path) -> None: ...


class LexicalRetriever(Protocol):
    """Sparse retrieval over the catalogue."""

    def search(self, queries: Sequence[str], k: int) -> tuple[Matrix, IdMatrix]: ...


class PairScorer(Protocol):
    """Scores (query, document) pairs; higher is more relevant."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


class ArtifactStore(Protocol):
    """Content-addressed storage for derived artifacts."""

    def manifest(self, kind: str, digest: str) -> dict[str, Any]: ...

    def path(self, kind: str, digest: str) -> Path: ...
