"""Offline cross-encoder scorer (sentence-transformers ``CrossEncoder``).

Used for evaluation and false-negative filtering, where throughput tricks do not matter; the
serving engine in ``sift.serving`` is the optimised path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sentence_transformers import CrossEncoder

from sift.domain.errors import ArtifactError

if TYPE_CHECKING:
    from collections.abc import Sequence


class CrossEncoderScorer:
    """Implements ``PairScorer``; returns raw relevance logits."""

    def __init__(
        self,
        name: str,
        *,
        device: str | None = None,
        batch_size: int = 128,
        max_length: int = 256,
        fp16: bool = False,
    ) -> None:
        self._model = CrossEncoder(name, device=device, max_length=max_length)
        if fp16:
            self._model.half()
        self._batch = batch_size

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Scores for ``(query, d)`` for each document."""
        return self.score_pairs([(query, d) for d in documents])

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Scores for arbitrary pairs, batched across queries."""
        if not pairs:
            return []
        out = self._model.predict(
            list(pairs), batch_size=self._batch, show_progress_bar=False, convert_to_numpy=True
        )
        scores = np.asarray(out, dtype=np.float64)
        if scores.ndim > 1 and scores.shape[1] != 1:
            # a multi-label head would interleave labels into one flat list of wrong length
            msg = f"cross-encoder returned {scores.shape[1]} labels per pair; expected one score"
            raise ArtifactError(msg)
        return scores.reshape(-1).tolist()
