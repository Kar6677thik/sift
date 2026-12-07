"""FAISS indexes behind the ``VectorIndex`` port: exact flat, HNSW and IVF-PQ.

Every index uses inner product on L2-normalised vectors (cosine similarity).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import faiss
import numpy as np

from sift.domain.errors import InvalidInputError

if TYPE_CHECKING:
    from pathlib import Path

    from sift.application.ports import IdMatrix, Matrix

TRAIN_SAMPLE = 200_000  # IVF/PQ training points; more adds build time with little gain
TRAIN_SEED = 1234


@dataclass(frozen=True, slots=True)
class IndexSpec:
    """Index family and its build-time parameters."""

    kind: str  # "flat" | "hnsw" | "ivfpq"
    hnsw_m: int = 32
    ef_construction: int = 200
    nlist: int = 2048
    pq_m: int = 48
    pq_bits: int = 8

    def name(self) -> str:
        """Short id used in result files."""
        if self.kind == "hnsw":
            return f"hnsw-m{self.hnsw_m}-efc{self.ef_construction}"
        if self.kind == "ivfpq":
            return f"ivfpq-nl{self.nlist}-m{self.pq_m}x{self.pq_bits}"
        return self.kind


class FaissIndex:
    """A FAISS index plus its query-time knob (efSearch or nprobe)."""

    def __init__(self, index: Any, spec: IndexSpec) -> None:  # noqa: ANN401 - faiss subclasses
        self._index = index
        self.spec = spec

    @classmethod
    def create(cls, spec: IndexSpec, dim: int) -> FaissIndex:
        """An empty index of the given family."""
        ip = faiss.METRIC_INNER_PRODUCT
        index: Any
        if spec.kind == "flat":
            index = faiss.IndexFlatIP(dim)
        elif spec.kind == "hnsw":
            index = faiss.IndexHNSWFlat(dim, spec.hnsw_m, ip)
            index.hnsw.efConstruction = spec.ef_construction
        elif spec.kind == "ivfpq":
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFPQ(quantizer, dim, spec.nlist, spec.pq_m, spec.pq_bits, ip)
        else:
            msg = f"unknown index kind {spec.kind!r}"
            raise InvalidInputError(msg)
        return cls(index, spec)

    @classmethod
    def load(cls, path: Path, spec: IndexSpec) -> FaissIndex:
        """Read an index written by :meth:`save`."""
        return cls(faiss.read_index(str(path)), spec)

    @property
    def size(self) -> int:
        """Number of stored vectors."""
        return int(self._index.ntotal)

    def add(self, vectors: Matrix) -> None:
        """Train if the family needs it, then add ``vectors`` (row order is the id)."""
        x = np.ascontiguousarray(vectors, dtype=np.float32)
        if not self._index.is_trained:
            rng = np.random.default_rng(TRAIN_SEED)
            n = min(TRAIN_SAMPLE, len(x))
            self._index.train(x[rng.choice(len(x), size=n, replace=False)])
        self._index.add(x)

    def set_search_param(self, value: int) -> None:
        """EfSearch for HNSW, nprobe for IVF; ignored for flat."""
        if self.spec.kind == "hnsw":
            self._index.hnsw.efSearch = value
        elif self.spec.kind == "ivfpq":
            self._index.nprobe = value

    def search(self, queries: Matrix, k: int) -> tuple[Matrix, IdMatrix]:
        """Top-``k`` (scores, row ids); -1 marks a missing result."""
        scores, ids = self._index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
        return scores.astype(np.float32), ids.astype(np.int64)

    def memory_bytes(self) -> int:
        """Serialised size, a close proxy for resident memory."""
        return int(faiss.serialize_index(self._index).size)

    def save(self, path: Path) -> None:
        """Write the index to ``path``."""
        faiss.write_index(self._index, str(path))
