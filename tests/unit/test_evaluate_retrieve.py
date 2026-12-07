from collections.abc import Sequence

import pytest

from sift.application.dataset import Catalogue, QuerySet
from sift.application.evaluate import Run, pairwise, per_query, summarise
from sift.application.retrieve import dense_run, fused_run, lexical_run, rerank_run
from sift.domain.errors import InvalidInputError
from sift.domain.model import EsciLabel, Judgement
from tests.fakes import BruteForceIndex, HashEncoder, KeywordRetriever

CAT = Catalogue(
    ids=["red-mug", "blue-mug", "red-shoe", "lamp"],
    titles=["red mug", "blue mug", "red shoe", "lamp"],
    texts=["red coffee mug", "blue coffee mug", "red running shoe", "desk lamp"],
)
QS = QuerySet(
    ids=["q1", "q2", "q3"],
    texts=["red mug", "running shoe", "garden hose"],
    judgements=[
        Judgement("q1", "red-mug", EsciLabel.EXACT),
        Judgement("q1", "blue-mug", EsciLabel.SUBSTITUTE),
        Judgement("q2", "red-shoe", EsciLabel.EXACT),
        Judgement("q3", "lamp", EsciLabel.IRRELEVANT),
    ],
)


def test_dense_lexical_and_fused_runs_rank_the_obvious_match_first() -> None:
    enc = HashEncoder()
    index = BruteForceIndex()
    index.add(enc.encode_items(CAT.texts))
    dense = dense_run("dense", enc, index, CAT, QS, k=3)
    lex = lexical_run("bm25", KeywordRetriever(CAT.texts), CAT, QS, k=3)
    fused = fused_run("hybrid", [dense, lex], k=3)
    for run in (dense, lex, fused):
        assert run.rankings["q1"][0] == "red-mug"
        assert run.rankings["q2"][0] == "red-shoe"
    assert lex.rankings["q3"] == []


def test_summary_excludes_queries_without_exact_from_recall() -> None:
    run = Run("r", {"q1": ["red-mug"], "q2": ["lamp"], "q3": []})
    rows = per_query(run, QS)
    s = summarise(rows)
    assert s["queries"] == 3
    assert s["queries_with_exact"] == 2
    assert s["recall@100"] == 0.5
    assert s["mrr@10"] == 0.5


def test_pairwise_reports_every_pair_and_metric() -> None:
    good = per_query(Run("good", {"q1": ["red-mug"], "q2": ["red-shoe"], "q3": []}), QS)
    bad = per_query(Run("bad", {"q1": ["lamp"], "q2": ["lamp"], "q3": []}), QS)
    mid = per_query(Run("mid", {"q1": ["red-mug"], "q2": ["lamp"], "q3": []}), QS)
    rows = pairwise(
        {"bad": bad, "mid": mid, "good": good}, ["ndcg@10", "recall@100"], seed=0, resamples=200
    )
    assert len(rows) == 6
    r = next(r for r in rows if r.metric == "recall@100" and (r.a, r.b) == ("bad", "good"))
    assert r.diff == 1.0
    assert r.n == 2
    assert all(r.p_holm >= r.p_value for r in rows)


def test_missing_query_is_an_error() -> None:
    with pytest.raises(InvalidInputError):
        per_query(Run("r", {"q1": []}), QS)
    a = per_query(Run("a", {"q1": [], "q2": [], "q3": []}), QS)
    with pytest.raises(InvalidInputError):
        pairwise({"a": a, "b": a[:1]}, ["ndcg@10"], seed=0, resamples=10)


class _LenScorer:
    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [float(len(d)) for _, d in pairs]


def test_rerank_reorders_only_the_head() -> None:
    run = Run("r", {"q1": ["a", "bbb", "cc", "dddd"], "q2": [], "q3": ["a"]})
    texts = {"a": "a", "bbb": "bbb", "cc": "cc", "dddd": "dddd"}
    out = rerank_run("rr", run, _LenScorer(), texts, QS, depth=3)
    assert out.rankings["q1"] == ["bbb", "cc", "a", "dddd"]
    assert out.rankings["q2"] == []
