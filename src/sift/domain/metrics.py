"""Ranking metrics (pure functions).

Conventions: ``ranking`` is an ordered sequence of item ids, best first; ``gains`` maps an item
id to its graded gain (unjudged items have gain 0). NDCG uses the linear-gain DCG of Järvelin
and Kekäläinen with the ideal ranking built from *all* judged gains of the query.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from sift.domain.errors import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _check_k(k: int) -> None:
    if k <= 0:
        msg = f"k must be positive, got {k}"
        raise InvalidInputError(msg)


def dcg_at_k(ranking: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    """Discounted cumulative gain of the first ``k`` positions."""
    _check_k(k)
    return sum(gains.get(item, 0.0) / math.log2(rank + 2) for rank, item in enumerate(ranking[:k]))


def ndcg_at_k(ranking: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    """DCG normalised by the best achievable DCG; 0 when the query has no positive gain."""
    _check_k(k)
    ideal = sorted((g for g in gains.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 2) for rank, g in enumerate(ideal))
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(ranking, gains, k) / idcg


def recall_at_k(ranking: Sequence[str], relevant: frozenset[str], k: int) -> float:
    """Fraction of ``relevant`` found in the first ``k`` positions; 0 if nothing is relevant."""
    _check_k(k)
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranking[:k])) / len(relevant)


def mrr_at_k(ranking: Sequence[str], relevant: frozenset[str], k: int) -> float:
    """Reciprocal rank of the first relevant item within ``k``, else 0."""
    _check_k(k)
    for rank, item in enumerate(ranking[:k]):
        if item in relevant:
            return 1.0 / (rank + 1)
    return 0.0
