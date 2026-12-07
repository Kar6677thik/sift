import pytest

from sift.domain.errors import InvalidInputError, SiftError
from sift.domain.model import EsciLabel, Query


def test_gains_follow_the_dataset_mapping() -> None:
    assert [EsciLabel(x).gain for x in "ESCI"] == [1.0, 0.1, 0.01, 0.0]


def test_empty_query_is_rejected() -> None:
    with pytest.raises(InvalidInputError):
        Query(id="q", text="  ")
    assert issubclass(InvalidInputError, SiftError)
