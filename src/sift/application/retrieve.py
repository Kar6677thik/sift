"""Batch retrieval use cases: run a retriever over a query set and return a ``Run``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from sift.application.evaluate import Run
from sift.domain.fusion import reciprocal_rank_fusion

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sift.application.dataset import Catalogue, QuerySet
    from sift.application.ports import IdMatrix, LexicalRetriever, QueryEncoder, VectorIndex

QUERY_BATCH = 1024


def _to_ids(rows: IdMatrix, item_ids: Sequence[str]) -> list[list[str]]:
    return [[item_ids[int(i)] for i in row if i >= 0] for row in rows]


def dense_run(
    name: str,
    encoder: QueryEncoder,
    index: VectorIndex,
    catalogue: Catalogue,
    queries: QuerySet,
    k: int,
) -> Run:
    """Query tower then ANN search, in batches."""
    rankings: dict[str, list[str]] = {}
    for start in range(0, len(queries), QUERY_BATCH):
        ids = queries.ids[start : start + QUERY_BATCH]
        vecs = encoder.encode_queries(queries.texts[start : start + QUERY_BATCH])
        _, rows = index.search(vecs, k)
        rankings.update(zip(ids, _to_ids(rows, catalogue.ids), strict=True))
    return Run(name, rankings)


def lexical_run(
    name: str, retriever: LexicalRetriever, catalogue: Catalogue, queries: QuerySet, k: int
) -> Run:
    """Sparse retrieval, in batches."""
    rankings: dict[str, list[str]] = {}
    for start in range(0, len(queries), QUERY_BATCH):
        ids = queries.ids[start : start + QUERY_BATCH]
        _, rows = retriever.search(queries.texts[start : start + QUERY_BATCH], k)
        rankings.update(zip(ids, _to_ids(rows, catalogue.ids), strict=True))
    return Run(name, rankings)


def fused_run(name: str, runs: Sequence[Run], k: int) -> Run:
    """Reciprocal rank fusion of several runs over the same queries."""
    first = runs[0]
    return Run(
        name,
        {
            qid: [s.item_id for s in reciprocal_rank_fusion([r.rankings[qid] for r in runs],
                                                            limit=k)]
            for qid in first.rankings
        },
    )  # fmt: skip


class BatchPairScorer(Protocol):
    """Scores many (query, document) pairs in one call (offline evaluation)."""

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


RERANK_CHUNK_QUERIES = 64


def rerank_run(
    name: str,
    run: Run,
    scorer: BatchPairScorer,
    texts: Mapping[str, str],
    queries: QuerySet,
    depth: int,
) -> Run:
    """Rescore the top ``depth`` items of each query; items below depth keep their order."""
    text_of = dict(zip(queries.ids, queries.texts, strict=True))
    rankings: dict[str, list[str]] = {}
    qids = list(queries.ids)
    for start in range(0, len(qids), RERANK_CHUNK_QUERIES):
        chunk = qids[start : start + RERANK_CHUNK_QUERIES]
        pairs = [(text_of[q], texts[i]) for q in chunk for i in run.rankings[q][:depth]]
        scores = iter(scorer.score_pairs(pairs))
        for q in chunk:
            head = list(run.rankings[q][:depth])
            s = [next(scores) for _ in head]
            order = sorted(range(len(head)), key=lambda j: -s[j])
            rankings[q] = [head[j] for j in order] + list(run.rankings[q][depth:])
    return Run(name, rankings)
