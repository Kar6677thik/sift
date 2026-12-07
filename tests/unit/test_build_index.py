import numpy as np

from sift.adapters.hashing_encoder import HashingEncoder
from sift.application.build_index import build_index
from tests.fakes import BruteForceIndex


def test_build_index_embeds_in_batches_and_preserves_row_order() -> None:
    texts = [f"product number {i} red mug" if i % 2 else f"lamp model{i}" for i in range(25)]
    enc = HashingEncoder(64)
    idx = BruteForceIndex()
    report = build_index(texts, enc, idx, batch=7)
    assert report.items == 25
    assert idx.size == 25
    _, ids = idx.search(enc.encode_queries(["lamp model4"]), 1)
    assert ids[0, 0] == 4
    assert build_index([], enc, BruteForceIndex()).items == 0


def test_hashing_encoder_is_normalised_and_deterministic() -> None:
    enc = HashingEncoder()
    a = enc.encode_queries(["Red mug", "red MUG"])
    assert np.allclose(a[0], a[1])
    assert np.isclose(np.linalg.norm(a[0]), 1.0)
    assert enc.encode_items([]).shape == (0, enc.dim)
    assert np.linalg.norm(enc.encode_items(["!"])[0]) == 0.0
