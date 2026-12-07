from pathlib import Path

import pytest

from sift.adapters.bm25 import Bm25Retriever
from sift.application.ports import LexicalRetriever
from tests.fakes import KeywordRetriever

DOCS = ["red coffee mugs", "blue coffee mug", "red running shoes", "desk lamp"]


@pytest.mark.parametrize("make", [Bm25Retriever.build, KeywordRetriever])
def test_lexical_contract(make: type, tmp_path: Path) -> None:
    r: LexicalRetriever = make(DOCS)
    _, ids = r.search(["red mug", "running shoe", "zebra"], 3)
    assert ids.shape == (3, 3)
    assert ids[0, 0] == 0
    assert ids[1, 0] == 2
    assert (ids[2] == -1).all()  # no term overlap, no results


def test_k_larger_than_corpus_is_padded() -> None:
    _, ids = Bm25Retriever.build(DOCS).search(["red"], 10)
    assert ids.shape == (1, 10)
    assert set(ids[0, 2:]) == {-1}


def test_bm25_roundtrip(tmp_path: Path) -> None:
    r = Bm25Retriever.build(DOCS)
    r.save(tmp_path / "bm25")
    again = Bm25Retriever.load(tmp_path / "bm25")
    assert (again.search(["desk"], 2)[1] == r.search(["desk"], 2)[1]).all()
