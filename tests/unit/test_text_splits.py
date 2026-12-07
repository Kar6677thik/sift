import pytest
from hypothesis import given
from hypothesis import strategies as st

from sift.domain.errors import InvalidInputError
from sift.domain.splits import choose_dev
from sift.domain.text import ProductFields, clean


def test_clean_strips_html_and_entities() -> None:
    assert clean("<b>Big</b>&amp;  <br/>bold\n") == "Big & bold"
    assert clean(None) == ""


def test_document_skips_empty_fields() -> None:
    f = ProductFields.from_raw(title="Mug", brand=None, color="red", bullets="", description="x")
    assert f.document() == "Mug | red | x"


def test_dev_split_is_deterministic_and_order_free() -> None:
    ids = [str(i) for i in range(100)]
    a = choose_dev(ids, 10, seed=1)
    assert a == choose_dev(reversed(ids), 10, seed=1)
    assert len(a) == 10
    assert a != choose_dev(ids, 10, seed=2)


def test_dev_split_size_checked() -> None:
    with pytest.raises(InvalidInputError):
        choose_dev(["a", "b"], 2, seed=0)


@given(st.text())
def test_clean_output_is_whitespace_normalised(raw: str) -> None:
    out = clean(raw)
    assert out == out.strip()
    assert "  " not in out
