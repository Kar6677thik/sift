"""Every VectorIndex implementation passes the same contract (CLAUDE.md §3, L in SOLID)."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from sift.adapters.faiss_index import FaissIndex, IndexSpec
from sift.application.ports import VectorIndex
from sift.domain.errors import InvalidInputError
from tests.fakes import BruteForceIndex

DIM = 32
N = 2000


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(N, DIM)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = x[:20] + 0.01 * rng.normal(size=(20, DIM)).astype(np.float32)
    return x, q


def _faiss(spec: IndexSpec) -> Callable[[], VectorIndex]:
    def make() -> VectorIndex:
        idx = FaissIndex.create(spec, DIM)
        idx.set_search_param(64)
        return idx

    return make


FACTORIES: dict[str, Callable[[], VectorIndex]] = {
    "fake": BruteForceIndex,
    "flat": _faiss(IndexSpec("flat")),
    "hnsw": _faiss(IndexSpec("hnsw", hnsw_m=16, ef_construction=64)),
    "ivfpq": _faiss(IndexSpec("ivfpq", nlist=16, pq_m=8, pq_bits=8)),
}


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_index_finds_near_duplicates(name: str, tmp_path: Path) -> None:
    x, q = _data()
    index = FACTORIES[name]()
    index.add(x)
    assert index.size == N
    scores, ids = index.search(q, 5)
    assert ids.shape == scores.shape == (20, 5)
    hit = np.mean(ids[:, 0] == np.arange(20))
    assert hit >= (0.8 if name == "ivfpq" else 1.0)
    assert np.all(np.diff(scores, axis=1) <= 1e-5)  # best first
    assert index.memory_bytes() > 0
    index.save(tmp_path / "idx")


def test_faiss_roundtrip_and_errors(tmp_path: Path) -> None:
    x, q = _data()
    idx = FaissIndex.create(IndexSpec("flat"), DIM)
    idx.add(x)
    idx.save(tmp_path / "f.index")
    again = FaissIndex.load(tmp_path / "f.index", IndexSpec("flat"))
    assert np.array_equal(again.search(q, 3)[1], idx.search(q, 3)[1])
    with pytest.raises(InvalidInputError):
        FaissIndex.create(IndexSpec("nope"), DIM)
    assert IndexSpec("hnsw").name() == "hnsw-m32-efc200"
    assert IndexSpec("ivfpq").name() == "ivfpq-nl2048-m48x8"
