"""Feature-hashing bag-of-words encoder: no model download, used by the demo deployment.

It implements both towers so the whole serving path can run in CI and in a laptop demo; its
retrieval quality is that of a crude lexical matcher and it is never used for results.
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sift.application.ports import Matrix

_TOKEN = re.compile(r"\w\w+")
DEFAULT_DIM = 256


class HashingEncoder:
    """Signed feature hashing of lower-cased word unigrams, L2-normalised."""

    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        """Embedding width."""
        return self._dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self._dim, dtype=np.float32)
        for tok in _TOKEN.findall(text.lower()):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
            v[h % self._dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = float(np.linalg.norm(v))
        return v / n if n else v

    def encode_queries(self, texts: Sequence[str]) -> Matrix:
        """Query tower."""
        if not texts:
            return np.zeros((0, self._dim), np.float32)
        return np.stack([self._vec(t) for t in texts])

    def encode_items(self, texts: Sequence[str]) -> Matrix:
        """Item tower (same function)."""
        return self.encode_queries(texts)
