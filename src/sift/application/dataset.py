"""In-memory views of a prepared dataset, independent of how it is stored."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sift.domain.model import EsciLabel, Judgement

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


@dataclass(frozen=True)
class Catalogue:
    """Items in a fixed order: index positions are the ANN/BM25 row ids."""

    ids: Sequence[str]
    titles: Sequence[str]
    texts: Sequence[str]

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class QuerySet:
    """Queries of one split and their judgements."""

    ids: Sequence[str]
    texts: Sequence[str]
    judgements: Sequence[Judgement]
    _gains: dict[str, dict[str, float]] = field(init=False, repr=False)
    _exact: dict[str, frozenset[str]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        gains: dict[str, dict[str, float]] = defaultdict(dict)
        exact: dict[str, set[str]] = defaultdict(set)
        for j in self.judgements:
            gains[j.query_id][j.item_id] = j.label.gain
            if j.label is EsciLabel.EXACT:
                exact[j.query_id].add(j.item_id)
        object.__setattr__(self, "_gains", dict(gains))
        object.__setattr__(self, "_exact", {q: frozenset(s) for q, s in exact.items()})

    def __len__(self) -> int:
        return len(self.ids)

    def gains(self, query_id: str) -> Mapping[str, float]:
        """Graded gains of every judged item of ``query_id``."""
        return self._gains.get(query_id, {})

    def exact(self, query_id: str) -> frozenset[str]:
        """Items labelled Exact: the relevant set for recall."""
        return self._exact.get(query_id, frozenset())

    def judged(self, query_id: str) -> list[str]:
        """Judged item ids of a query in a stable order (the Task 1 rerank pool)."""
        return sorted(self.gains(query_id))
