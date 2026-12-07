"""Evaluate use case: per-query metrics for runs and paired comparisons between runs."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sift.domain.errors import InvalidInputError
from sift.domain.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from sift.domain.stats import compare, holm

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sift.application.dataset import QuerySet

METRICS = ("ndcg@10", "recall@100", "recall@500", "mrr@10")


@dataclass(frozen=True)
class Run:
    """A ranked list of item ids per query, in the query set's order."""

    name: str
    rankings: Mapping[str, Sequence[str]]


def per_query(run: Run, queries: QuerySet) -> list[dict[str, float | str]]:
    """One row per query: every metric in ``METRICS``.

    Queries without any Exact item stay in (recall 0 is not defined for them, so they are
    reported but excluded from recall means by the caller via ``n_exact``).
    """
    rows: list[dict[str, float | str]] = []
    for qid in queries.ids:
        ranking = run.rankings.get(qid)
        if ranking is None:
            msg = f"run {run.name!r} has no ranking for query {qid}"
            raise InvalidInputError(msg)
        gains = queries.gains(qid)
        exact = queries.exact(qid)
        rows.append({
            "query_id": qid,
            "ndcg@10": ndcg_at_k(ranking, gains, 10),
            "recall@100": recall_at_k(ranking, exact, 100),
            "recall@500": recall_at_k(ranking, exact, 500),
            "mrr@10": mrr_at_k(ranking, exact, 10),
            "n_exact": float(len(exact)),
        })  # fmt: skip
    return rows


def summarise(rows: Sequence[Mapping[str, float | str]]) -> dict[str, float]:
    """Mean of each metric; recall and MRR over queries that have at least one Exact item."""
    out: dict[str, float] = {"queries": float(len(rows))}
    with_exact = [r for r in rows if float(r["n_exact"]) > 0]
    out["queries_with_exact"] = float(len(with_exact))
    for m in METRICS:
        pool = rows if m.startswith("ndcg") else with_exact
        out[m] = sum(float(r[m]) for r in pool) / len(pool) if pool else 0.0
    return out


@dataclass(frozen=True)
class PairRow:
    """One paired comparison ``b`` vs ``a`` on one metric."""

    metric: str
    a: str
    b: str
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float
    p_holm: float
    n: int


def pairwise(
    per_run: Mapping[str, Sequence[Mapping[str, float | str]]],
    metrics: Sequence[str],
    *,
    seed: int,
    resamples: int = 10_000,
) -> list[PairRow]:
    """Every pair of runs on every metric, Holm-adjusted within each metric."""
    names = list(per_run)
    out: list[PairRow] = []
    for metric in metrics:
        rows = []
        for a, b in itertools.combinations(names, 2):
            xa, xb = _aligned(per_run[a], per_run[b], metric)
            r = compare(xa, xb, seed=seed, resamples=resamples)
            rows.append((a, b, r))
        adjusted = holm([r.p_value for _, _, r in rows])
        out.extend(
            PairRow(metric, a, b, r.mean_a, r.mean_b, r.diff, r.ci_low, r.ci_high,
                    r.p_value, p, r.n)
            for (a, b, r), p in zip(rows, adjusted, strict=True)
        )  # fmt: skip
    return out


def _aligned(
    ra: Sequence[Mapping[str, float | str]], rb: Sequence[Mapping[str, float | str]], metric: str
) -> tuple[list[float], list[float]]:
    by_b = {r["query_id"]: r for r in rb}
    restrict = not metric.startswith("ndcg")
    xa: list[float] = []
    xb: list[float] = []
    for r in ra:
        other = by_b.get(r["query_id"])
        if other is None:
            msg = f"runs are not paired: query {r['query_id']} missing"
            raise InvalidInputError(msg)
        if restrict and float(r["n_exact"]) == 0:
            continue
        xa.append(float(r[metric]))
        xb.append(float(other[metric]))
    return xa, xb
