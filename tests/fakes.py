"""Hand-written fakes for ports (no mocks)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sift.application.ports import IdMatrix, Matrix


class HashEncoder:
    """Bag-of-words hashing encoder: deterministic, no model."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self._dim, dtype=np.float32)
        for tok in text.lower().split():
            v[sum(map(ord, tok)) % self._dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_queries(self, texts: Sequence[str]) -> Matrix:
        return np.stack([self._vec(t) for t in texts]).astype(np.float32)

    def encode_items(self, texts: Sequence[str]) -> Matrix:
        return self.encode_queries(texts)


class BruteForceIndex:
    def __init__(self) -> None:
        self._x = np.zeros((0, 0), dtype=np.float32)

    @property
    def size(self) -> int:
        return len(self._x)

    def add(self, vectors: Matrix) -> None:
        self._x = vectors if self._x.size == 0 else np.vstack([self._x, vectors])

    def search(self, queries: Matrix, k: int) -> tuple[Matrix, IdMatrix]:
        s = queries @ self._x.T
        idx = np.argsort(-s, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(s, idx, 1).astype(np.float32), idx.astype(np.int64)

    def memory_bytes(self) -> int:
        return int(self._x.nbytes)

    def save(self, path: Path) -> None:
        np.save(path, self._x)


class KeywordRetriever:
    def __init__(self, docs: Sequence[str]) -> None:
        self._docs = [set(d.lower().split()) for d in docs]

    def search(self, queries: Sequence[str], k: int) -> tuple[Matrix, IdMatrix]:
        scores = np.array(
            [[len(set(q.lower().split()) & d) for d in self._docs] for q in queries],
            dtype=np.float32,
        )
        idx = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        top = np.take_along_axis(scores, idx, 1)
        idx = np.where(top > 0, idx, -1)
        return top, idx.astype(np.int64)
