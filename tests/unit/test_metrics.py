import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sift.domain.errors import InvalidInputError
from sift.domain.metrics import dcg_at_k, mrr_at_k, ndcg_at_k, recall_at_k

ids = st.lists(st.text(alphabet="abcdefgh", min_size=1, max_size=2), unique=True, max_size=12)


def test_ndcg_hand_computed() -> None:
    gains = {"a": 1.0, "b": 0.1, "c": 0.0}
    ranking = ["c", "a", "b"]
    dcg = 1.0 / math.log2(3) + 0.1 / math.log2(4)
    idcg = 1.0 + 0.1 / math.log2(3)
    assert dcg_at_k(ranking, gains, 10) == pytest.approx(dcg)
    assert ndcg_at_k(ranking, gains, 10) == pytest.approx(dcg / idcg)


def test_ideal_uses_all_judgements_not_only_retrieved() -> None:
    assert ndcg_at_k(["a"], {"a": 1.0, "b": 1.0}, 10) < 1.0


def test_no_positive_gain_gives_zero() -> None:
    assert ndcg_at_k(["a"], {"a": 0.0}, 10) == 0.0
    assert recall_at_k(["a"], frozenset(), 10) == 0.0


def test_recall_and_mrr() -> None:
    rel = frozenset({"b", "d"})
    assert recall_at_k(["a", "b", "c"], rel, 2) == 0.5
    assert mrr_at_k(["a", "b", "c"], rel, 10) == 0.5
    assert mrr_at_k(["a", "c"], rel, 10) == 0.0


def test_k_must_be_positive() -> None:
    with pytest.raises(InvalidInputError):
        dcg_at_k([], {}, 0)
    with pytest.raises(InvalidInputError):
        ndcg_at_k([], {}, 0)
    with pytest.raises(InvalidInputError):
        recall_at_k([], frozenset(), 0)
    with pytest.raises(InvalidInputError):
        mrr_at_k([], frozenset(), -1)


@given(ids, st.data())
def test_ndcg_bounded_and_ideal_is_one(ranking: list[str], data: st.DataObject) -> None:
    gains = {i: data.draw(st.sampled_from([0.0, 0.01, 0.1, 1.0])) for i in ranking}
    value = ndcg_at_k(ranking, gains, 5)
    assert 0.0 <= value <= 1.0 + 1e-12
    ideal = sorted(ranking, key=lambda i: -gains[i])
    if any(g > 0 for g in gains.values()):
        assert ndcg_at_k(ideal, gains, 5) == pytest.approx(1.0)


@given(ids, ids)
def test_recall_monotone_in_k(ranking: list[str], rel: list[str]) -> None:
    relevant = frozenset(rel)
    values = [recall_at_k(ranking, relevant, k) for k in range(1, 14)]
    assert values == sorted(values)
