"""Entities and value objects shared by every layer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from sift.domain.errors import InvalidInputError


class EsciLabel(StrEnum):
    """Shopping Queries Dataset relevance labels (Reddy et al., 2022)."""

    EXACT = "E"
    SUBSTITUTE = "S"
    COMPLEMENT = "C"
    IRRELEVANT = "I"

    @property
    def gain(self) -> float:
        """Graded gain used by NDCG; the mapping is the one the dataset paper uses."""
        return _GAINS[self]


_GAINS: dict[EsciLabel, float] = {
    EsciLabel.EXACT: 1.0,
    EsciLabel.SUBSTITUTE: 0.1,
    EsciLabel.COMPLEMENT: 0.01,
    EsciLabel.IRRELEVANT: 0.0,
}


@dataclass(frozen=True, slots=True)
class Query:
    """A search query; ``id`` is the dataset's query id, or a hash for ad-hoc queries."""

    id: str
    text: str

    def __post_init__(self) -> None:
        if not self.text.strip():
            msg = "query text must not be empty"
            raise InvalidInputError(msg)


@dataclass(frozen=True, slots=True)
class Item:
    """A catalogue product. ``text`` is the full document the rankers see."""

    id: str
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class Judgement:
    """One graded (query, item) label."""

    query_id: str
    item_id: str
    label: EsciLabel


@dataclass(frozen=True, slots=True)
class ScoredItem:
    """An item id with a score from some stage; higher is better."""

    item_id: str
    score: float
