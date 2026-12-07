from hypothesis import given
from hypothesis import strategies as st

from sift.domain.compression import COMPRESSORS, extractive, title_only, truncate
from sift.domain.text import ProductFields

F = ProductFields(
    title="Acme Mug 12oz",
    brand="Acme",
    color="Red",
    bullets="Ceramic body. Dishwasher safe! Holds 12 ounces. Gift box.",
    description="A long marketing description " * 20,
)


def test_compressors() -> None:
    assert title_only(F) == "Acme Mug 12oz"
    assert truncate(F, 3) == "Acme Mug 12oz"
    assert extractive(F) == "Acme Mug 12oz | Acme | Red | Ceramic body. | Dishwasher safe!"
    assert set(COMPRESSORS) == {"full", "title", "truncate", "extractive"}


words = st.lists(st.text(alphabet="abc .!", min_size=1, max_size=8), max_size=60)


@given(words, words)
def test_compressed_never_longer_than_full(title: list[str], bullets: list[str]) -> None:
    f = ProductFields(" ".join(title), "b", "", " ".join(bullets), "d " * 50)
    full_len = len(COMPRESSORS["full"](f).split())
    for name, fn in COMPRESSORS.items():
        assert len(fn(f).split()) <= full_len, name
