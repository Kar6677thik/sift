"""Offline item tower: embed the whole catalogue in batches and fill a vector index.

This is the "nightly rebuild" of the two-tower design: only the query tower runs online.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sift.application.ports import ItemEncoder, VectorIndex

EMBED_BATCH = 8192


@dataclass(frozen=True)
class BuildReport:
    """What the batch job did and how long each phase took."""

    items: int
    embed_s: float
    index_s: float


def build_index(texts: Sequence[str], encoder: ItemEncoder, index: VectorIndex,
                batch: int = EMBED_BATCH) -> BuildReport:  # fmt: skip
    """Embed ``texts`` in row order and add them to ``index`` (row position = item id)."""
    embed_s = 0.0
    index_s = 0.0
    chunks = []
    for start in range(0, len(texts), batch):
        t0 = time.perf_counter()
        chunks.append(encoder.encode_items(texts[start : start + batch]))
        embed_s += time.perf_counter() - t0
    if chunks:
        import numpy as np  # noqa: PLC0415 - numeric glue only

        t0 = time.perf_counter()
        index.add(np.vstack(chunks))
        index_s = time.perf_counter() - t0
    return BuildReport(items=len(texts), embed_s=embed_s, index_s=index_s)
