"""Reciprocal rank fusion (Cormack, Clarke and Büttcher, SIGIR 2009)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sift.domain.model import ScoredItem

if TYPE_CHECKING:
    from collections.abc import Sequence

RRF_K = 60  # the constant from the original paper; robust across collections


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], *, k: int = RRF_K, limit: int | None = None
) -> list[ScoredItem]:
    """Fuse ranked id lists by summing ``1 / (k + rank)``; ties break by first appearance."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda kv: -kv[1])
    if limit is not None:
        fused = fused[:limit]
    return [ScoredItem(item_id=i, score=s) for i, s in fused]
