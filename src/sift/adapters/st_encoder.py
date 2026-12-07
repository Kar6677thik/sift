"""Bi-encoder towers backed by sentence-transformers.

Both towers share weights (a Siamese two-tower, as in the bge/e5 families); they differ only
in the query instruction prefix and in when they run: the item tower offline, the query tower
online.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sentence_transformers import SentenceTransformer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sift.application.ports import Matrix

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_MAX_SEQ = 256


class SentenceTransformerEncoder:
    """Implements both ``QueryEncoder`` and ``ItemEncoder``."""

    def __init__(
        self,
        model: SentenceTransformer,
        *,
        query_prefix: str = "",
        batch_size: int = 128,
    ) -> None:
        self._model = model
        self._prefix = query_prefix
        self._batch = batch_size

    @classmethod
    def load(
        cls,
        name_or_path: str,
        *,
        device: str | None = None,
        query_prefix: str = "",
        batch_size: int = 128,
        max_seq_length: int = DEFAULT_MAX_SEQ,
        fp16: bool = False,
    ) -> SentenceTransformerEncoder:
        """Load a model from the Hub or a local directory (optionally cast to FP16)."""
        model = SentenceTransformer(name_or_path, device=device)
        model.max_seq_length = max_seq_length
        if fp16:
            model.half()
        return cls(model, query_prefix=query_prefix, batch_size=batch_size)

    @property
    def model(self) -> SentenceTransformer:
        """The underlying model (the trainer fine-tunes it in place)."""
        return self._model

    @property
    def dim(self) -> int:
        """Embedding width."""
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            msg = "model does not report an embedding dimension"
            raise ValueError(msg)
        return int(dim)

    def _encode(self, texts: Sequence[str]) -> Matrix:
        out = self._model.encode(
            list(texts),
            batch_size=self._batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(out, dtype=np.float32)

    def encode_queries(self, texts: Sequence[str]) -> Matrix:
        """Query tower: instruction prefix plus the shared encoder."""
        return self._encode([self._prefix + t for t in texts])

    def encode_items(self, texts: Sequence[str]) -> Matrix:
        """Item tower: documents as-is."""
        return self._encode(texts)
