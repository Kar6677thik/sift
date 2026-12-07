"""BM25 baseline over the catalogue using ``bm25s`` (Lù, 2024) with Snowball stemming."""

from __future__ import annotations

from typing import TYPE_CHECKING

import bm25s
import numpy as np
import Stemmer

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from sift.application.ports import IdMatrix, Matrix

STOPWORDS = "en"
LANGUAGE = "english"


class Bm25Retriever:
    """Lucene-variant BM25 (k1=1.5, b=0.75, the bm25s defaults)."""

    def __init__(self, index: bm25s.BM25) -> None:
        self._index = index
        self._stemmer = Stemmer.Stemmer(LANGUAGE)

    @classmethod
    def build(cls, documents: Sequence[str]) -> Bm25Retriever:
        """Tokenise and index ``documents``; row position is the item id."""
        stemmer = Stemmer.Stemmer(LANGUAGE)
        tokens = bm25s.tokenize(
            list(documents), stopwords=STOPWORDS, stemmer=stemmer, show_progress=False
        )
        index = bm25s.BM25()
        index.index(tokens, show_progress=False)
        return cls(index)

    @classmethod
    def load(cls, directory: Path) -> Bm25Retriever:
        """Load an index written by :meth:`save`."""
        return cls(bm25s.BM25.load(str(directory)))

    def save(self, directory: Path) -> None:
        """Persist the sparse index (no corpus copy)."""
        self._index.save(str(directory), show_progress=False)

    def search(self, queries: Sequence[str], k: int) -> tuple[Matrix, IdMatrix]:
        """Top-``k`` rows per query; rows with fewer matches are padded with -1."""
        tokens = bm25s.tokenize(
            list(queries), stopwords=STOPWORDS, stemmer=self._stemmer, show_progress=False
        )
        n_docs = int(self._index.scores["num_docs"])
        top = min(k, n_docs)
        docs, scores = self._index.retrieve(tokens, k=top, show_progress=False, n_threads=0)
        ids = np.full((len(queries), k), -1, dtype=np.int64)
        sc = np.zeros((len(queries), k), dtype=np.float32)
        ids[:, :top] = np.asarray(docs, dtype=np.int64)
        sc[:, :top] = np.asarray(scores, dtype=np.float32)
        ids[sc <= 0] = -1  # bm25s fills short result lists with zero-score rows
        return sc, ids
