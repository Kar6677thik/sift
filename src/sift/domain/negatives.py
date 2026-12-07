"""Negative-sampling strategies for two-tower training (pure policies, one class each).

Every strategy turns (query, positive) pairs into training examples with at most one explicit
negative; in-batch negatives come from the loss for all of them. Strategies differ only in
*where* the explicit negative comes from, so the ablation changes one thing at a time:

(a) ``RandomNegatives``      uniform over the catalogue
(b) ``InBatchOnly``          no explicit negative
(c) ``MinedNegatives``       sampled from a lexical retriever's top ranks (BM25 hard negatives)
(d) ``LabelledNegatives``    ESCI "Irrelevant" items of the same query (Airbnb's seen-not-booked)
(e) ``FilteredMinedNegatives`` (c) minus candidates a cross-encoder scores above a threshold,
                              which are likely unlabelled positives (RocketQA-style denoising)

No strategy ever returns an item judged E, S or C for that query.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from sift.domain.errors import InvalidInputError

if TYPE_CHECKING:
    import random
    from collections.abc import Mapping, Sequence


@dataclass(frozen=True, slots=True)
class PairExample:
    """One training example: query, positive item, optional explicit negative item."""

    query_id: str
    positive: str
    negative: str | None


@dataclass(frozen=True)
class TrainingPool:
    """Everything a strategy may draw from.

    ``judged_non_negative[q]`` are items labelled E/S/C for ``q``: never usable as negatives.
    """

    positives: Mapping[str, Sequence[str]]
    judged_non_negative: Mapping[str, frozenset[str]]
    catalogue: Sequence[str]
    irrelevant: Mapping[str, Sequence[str]]
    mined: Mapping[str, Sequence[str]]


class NegativeStrategy(Protocol):
    """Builds training examples from a pool."""

    @property
    def name(self) -> str:
        """Short id used in run names."""
        ...

    def examples(self, pool: TrainingPool, rng: random.Random) -> list[PairExample]:
        """One example per (query, positive) pair, in a deterministic order."""
        ...


def _pairs(pool: TrainingPool) -> list[tuple[str, str]]:
    return [(q, p) for q in sorted(pool.positives) for p in pool.positives[q]]


def _usable(pool: TrainingPool, q: str, candidates: Sequence[str]) -> list[str]:
    banned = pool.judged_non_negative.get(q, frozenset())
    return [c for c in candidates if c not in banned]


MAX_RANDOM_TRIES = 50


def _random_negative(pool: TrainingPool, q: str, rng: random.Random) -> str:
    banned = pool.judged_non_negative.get(q, frozenset())
    for _ in range(MAX_RANDOM_TRIES):
        c = pool.catalogue[rng.randrange(len(pool.catalogue))]
        if c not in banned:
            return c
    eligible = [c for c in pool.catalogue if c not in banned]  # exact, after rejection fails
    if not eligible:
        msg = f"no eligible random negative for query {q}"
        raise InvalidInputError(msg)
    return eligible[rng.randrange(len(eligible))]


@dataclass(frozen=True)
class InBatchOnly:
    """(b) MultipleNegativesRankingLoss with in-batch negatives only."""

    name: str = "in-batch"

    def examples(self, pool: TrainingPool, rng: random.Random) -> list[PairExample]:  # noqa: ARG002
        """No explicit negatives."""
        return [PairExample(q, p, None) for q, p in _pairs(pool)]


@dataclass(frozen=True)
class RandomNegatives:
    """(a) One uniformly random catalogue item per pair."""

    name: str = "random"

    def examples(self, pool: TrainingPool, rng: random.Random) -> list[PairExample]:
        """Random negatives, never a judged E/S/C item of the query."""
        return [PairExample(q, p, _random_negative(pool, q, rng)) for q, p in _pairs(pool)]


@dataclass(frozen=True)
class MinedNegatives:
    """(c) A random pick from the top ``depth`` lexical results that is not judged positive."""

    depth: int = 30
    name: str = "bm25-hard"

    def examples(self, pool: TrainingPool, rng: random.Random) -> list[PairExample]:
        """Hard negatives; falls back to random when the mined list has nothing usable."""
        out = []
        for q, p in _pairs(pool):
            usable = _usable(pool, q, pool.mined.get(q, ())[: self.depth])
            neg = rng.choice(usable) if usable else _random_negative(pool, q, rng)
            out.append(PairExample(q, p, neg))
        return out


@dataclass(frozen=True)
class LabelledNegatives:
    """(d) An ESCI "Irrelevant" item of the same query; random when the query has none."""

    name: str = "esci-irrelevant"

    def examples(self, pool: TrainingPool, rng: random.Random) -> list[PairExample]:
        """Labelled negatives with a random fallback (the fallback rate is reported)."""
        out = []
        for q, p in _pairs(pool):
            irr = list(pool.irrelevant.get(q, ()))
            neg = rng.choice(irr) if irr else _random_negative(pool, q, rng)
            out.append(PairExample(q, p, neg))
        return out


@dataclass(frozen=True)
class FilteredMinedNegatives:
    """(e) Mined negatives whose cross-encoder score is below ``threshold``.

    ``scores[(q, item)]`` holds cross-encoder scores for the mined candidates.
    """

    scores: Mapping[tuple[str, str], float]
    threshold: float
    depth: int = 30
    name: str = "bm25-hard-filtered"

    def keep(self, q: str, item: str) -> bool:
        """False for a likely false negative; unscored candidates are kept."""
        return self.scores.get((q, item), float("-inf")) < self.threshold

    def examples(self, pool: TrainingPool, rng: random.Random) -> list[PairExample]:
        """Denoised hard negatives with a random fallback."""
        out = []
        for q, p in _pairs(pool):
            usable = [
                c for c in _usable(pool, q, pool.mined.get(q, ())[: self.depth]) if self.keep(q, c)
            ]
            neg = rng.choice(usable) if usable else _random_negative(pool, q, rng)
            out.append(PairExample(q, p, neg))
        return out


def fallback_rate(examples: Sequence[PairExample], preferred: Mapping[str, Sequence[str]]) -> float:
    """Share of examples whose negative did not come from ``preferred[q]`` (diagnostics)."""
    with_neg = [e for e in examples if e.negative is not None]
    if not with_neg:
        return 0.0
    miss = sum(1 for e in with_neg if e.negative not in set(preferred.get(e.query_id, ())))
    return miss / len(with_neg)
