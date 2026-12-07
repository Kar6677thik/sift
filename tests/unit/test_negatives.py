import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sift.domain.errors import InvalidInputError
from sift.domain.negatives import (
    FilteredMinedNegatives,
    InBatchOnly,
    LabelledNegatives,
    MinedNegatives,
    NegativeStrategy,
    RandomNegatives,
    TrainingPool,
    fallback_rate,
)

CATALOGUE = [f"i{n}" for n in range(50)]
POOL = TrainingPool(
    positives={"q1": ["i0", "i1"], "q2": ["i2"]},
    judged_non_negative={"q1": frozenset({"i0", "i1", "i5"}), "q2": frozenset({"i2"})},
    catalogue=CATALOGUE,
    irrelevant={"q1": ["i9"]},
    mined={"q1": ["i0", "i5", "i7", "i8"], "q2": ["i2"]},
)
STRATEGIES: list[NegativeStrategy] = [
    InBatchOnly(),
    RandomNegatives(),
    MinedNegatives(depth=3),
    LabelledNegatives(),
    FilteredMinedNegatives(scores={("q1", "i7"): 5.0, ("q1", "i8"): -2.0}, threshold=0.0),
]


@pytest.mark.parametrize("strategy", STRATEGIES, ids=lambda s: s.name)
def test_one_example_per_pair_and_never_a_judged_item(strategy: NegativeStrategy) -> None:
    ex = strategy.examples(POOL, random.Random(0))
    assert [(e.query_id, e.positive) for e in ex] == [("q1", "i0"), ("q1", "i1"), ("q2", "i2")]
    for e in ex:
        assert e.negative not in POOL.judged_non_negative[e.query_id]


def test_strategies_draw_from_their_source() -> None:
    rng = random.Random(0)
    assert all(e.negative is None for e in InBatchOnly().examples(POOL, rng))
    mined = MinedNegatives(depth=3).examples(POOL, rng)
    assert mined[0].negative == "i7"  # i0 and i5 are judged; i8 is beyond depth 3
    labelled = LabelledNegatives().examples(POOL, rng)
    assert labelled[0].negative == "i9"
    assert labelled[2].negative in CATALOGUE  # q2 has no Irrelevant: random fallback
    filtered = STRATEGIES[-1].examples(POOL, rng)
    assert filtered[0].negative == "i8"  # i7 scored above threshold: likely false negative
    assert fallback_rate(labelled, POOL.irrelevant) == pytest.approx(1 / 3)
    assert fallback_rate(InBatchOnly().examples(POOL, rng), POOL.irrelevant) == 0.0


def test_random_negative_gives_up_when_everything_is_judged() -> None:
    pool = TrainingPool({"q": ["a"]}, {"q": frozenset({"a"})}, ["a"], {}, {})
    with pytest.raises(InvalidInputError):
        RandomNegatives().examples(pool, random.Random(0))


@settings(max_examples=30)
@given(st.integers(0, 10_000))
def test_deterministic_for_a_seed(seed: int) -> None:
    for s in STRATEGIES:
        assert s.examples(POOL, random.Random(seed)) == s.examples(POOL, random.Random(seed))


def test_random_negative_falls_back_to_the_only_eligible_item() -> None:
    catalogue = [f"i{n}" for n in range(1000)]
    banned = frozenset(catalogue[:-1])  # 999 of 1000 banned: rejection sampling will fail
    pool = TrainingPool({"q": ["i0"]}, {"q": banned}, catalogue, {}, {})
    (ex,) = RandomNegatives().examples(pool, random.Random(0))
    assert ex.negative == "i999"
