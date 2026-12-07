import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sift.domain.errors import InvalidInputError
from sift.domain.stats import bootstrap_ci, compare, holm, randomisation_test


def test_clear_improvement_is_significant() -> None:
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, 300)
    b = a + 0.05 + rng.normal(0, 0.01, 300)
    r = compare(a.tolist(), b.tolist(), seed=1, resamples=2000)
    assert r.p_value < 0.01
    assert r.ci_low > 0 < r.ci_high
    assert r.diff == pytest.approx(0.05, abs=0.01)
    assert r.n == 300


def test_identical_systems_are_not_significant() -> None:
    a = [0.1, 0.5, 0.9, 0.3]
    assert randomisation_test(a, a, seed=0, resamples=500) == 1.0
    assert bootstrap_ci(a, a, seed=0, resamples=500) == (0.0, 0.0)


def test_noise_is_not_significant() -> None:
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 1, 200)
    b = a + rng.normal(0, 0.1, 200)
    assert randomisation_test(a.tolist(), b.tolist(), seed=0, resamples=2000) > 0.05


def test_shape_mismatch_rejected() -> None:
    with pytest.raises(InvalidInputError):
        compare([1.0], [1.0, 2.0], seed=0)
    with pytest.raises(InvalidInputError):
        compare([], [], seed=0)


def test_holm_known_values() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([]) == []


@settings(max_examples=50)
@given(st.lists(st.floats(0, 1), min_size=1, max_size=20))
def test_holm_is_monotone_and_dominates(ps: list[float]) -> None:
    adj = holm(ps)
    assert all(q >= p - 1e-12 and q <= 1.0 for p, q in zip(ps, adj, strict=True))
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    assert [adj[i] for i in order] == sorted(adj)
