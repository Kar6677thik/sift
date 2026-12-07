from sift.application.dataset import QuerySet
from sift.domain.model import EsciLabel, Judgement


def test_queryset_views() -> None:
    qs = QuerySet(
        ids=["q1"],
        texts=["mug"],
        judgements=[
            Judgement("q1", "b", EsciLabel.SUBSTITUTE),
            Judgement("q1", "a", EsciLabel.EXACT),
        ],
    )
    assert qs.gains("q1") == {"a": 1.0, "b": 0.1}
    assert qs.exact("q1") == frozenset({"a"})
    assert qs.judged("q1") == ["a", "b"]
    assert qs.gains("zz") == {}
    assert qs.exact("zz") == frozenset()
    assert len(qs) == 1
