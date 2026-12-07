"""Every optimisation scores the same token sequences: results must match the naive path."""

import copy
from pathlib import Path

import numpy as np
import pytest

from sift.serving.backends import CrossEncoderBackend, YesNoLlmBackend
from sift.serving.onnx_backend import (
    OnnxCrossEncoderBackend,
    export,
    onnx_cache_key,
    publish_atomically,
    quantize_int8,
)
from sift.serving.options import EngineOptions
from tests import tiny_models

GROUPS = [
    ("red coffee mug", ["red mug", "blue coffee mug for men", "lamp", "cheap red shoe"]),
    ("running shoe", ["running shoe for women", "desk lamp large small", "green"]),
    ("lamp", []),
]
NAIVE = EngineOptions()
VARIANTS = [
    EngineOptions(forward_batch=4),
    EngineOptions(forward_batch=4, batch_tokenize=True),
    EngineOptions(forward_batch=3, batch_tokenize=True, length_buckets=True),
]


@pytest.fixture(scope="module")
def tok():  # type: ignore[no-untyped-def]
    return tiny_models.tokenizer()


def test_cross_encoder_variants_match_naive(tok) -> None:  # type: ignore[no-untyped-def]
    be = CrossEncoderBackend(tiny_models.cross_encoder(len(tok)), tok, device="cpu")
    base = be.score_groups(GROUPS, NAIVE)
    assert [len(s) for s in base] == [4, 3, 0]
    for opts in VARIANTS:
        got = be.score_groups(GROUPS, opts)
        for a, b in zip(base, got, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)


LLM_VARIANTS = [
    *VARIANTS,
    EngineOptions(forward_batch=4, batch_tokenize=True, single_forward=True),
    EngineOptions(forward_batch=2, batch_tokenize=True, single_forward=True, length_buckets=True),
    EngineOptions(forward_batch=4, batch_tokenize=True, single_forward=True, prefix_kv=True),
    EngineOptions(forward_batch=2, single_forward=True, prefix_kv=True, length_buckets=True),
]


def test_llm_variants_match_generate(tok) -> None:  # type: ignore[no-untyped-def]
    be = YesNoLlmBackend(tiny_models.qwen(len(tok)), tok, device="cpu", max_doc_tokens=6)
    base = be.score_groups(GROUPS, NAIVE)
    flat = [x for s in base for x in s]
    assert all(0.0 < x < 1.0 for x in flat)
    assert len(set(np.round(flat, 6))) > 1  # scores actually depend on the document
    for opts in LLM_VARIANTS:
        got = be.score_groups(GROUPS, opts)
        for a, b in zip(base, got, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5, err_msg=opts.label())


def test_shared_prefix_is_a_true_prefix(tok) -> None:  # type: ignore[no-untyped-def]
    be = YesNoLlmBackend(tiny_models.qwen(len(tok)), tok, device="cpu")
    prefixes, tails = be.sequences(GROUPS[:1], batched=True)
    assert all(p == prefixes[0] for p in prefixes)
    assert len(tails) == 4


def test_label() -> None:
    assert NAIVE.label() == "fb1"
    assert EngineOptions(forward_batch=8, gc_freeze=True).label() == "fb8+gc-freeze"


def test_onnx_backend_matches_torch(tok, tmp_path) -> None:  # type: ignore[no-untyped-def]
    model = tiny_models.cross_encoder(len(tok))
    torch_be = CrossEncoderBackend(model, tok, device="cpu")
    export(model, tok, tmp_path / "m.onnx")
    quantize_int8(tmp_path / "m.onnx", tmp_path / "m.int8.onnx")
    opts = EngineOptions(forward_batch=4, batch_tokenize=True)
    expected = torch_be.score_groups(GROUPS, opts)
    got = OnnxCrossEncoderBackend(tmp_path / "m.onnx", tok).score_groups(GROUPS, opts)
    for a, b in zip(expected, got, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-4)
    q = OnnxCrossEncoderBackend(tmp_path / "m.int8.onnx", tok).score_groups(GROUPS, opts)
    assert [len(s) for s in q] == [4, 3, 0]
    assert np.isfinite([x for s in q for x in s]).all()
    # int8 quality is measured on the real model in the benchmark; here only the mechanics
    assert (tmp_path / "m.int8.onnx").stat().st_size < (tmp_path / "m.onnx").stat().st_size


@pytest.mark.parametrize(
    "inputs", [["input_ids", "attention_mask"], ["input_ids", "token_type_ids"]]
)
def test_onnx_export_binds_whatever_inputs_the_tokenizer_emits(tok, tmp_path, inputs) -> None:  # type: ignore[no-untyped-def]
    roberta_like = copy.deepcopy(tok)
    roberta_like.model_input_names = inputs
    model = tiny_models.cross_encoder(len(tok))
    export(model, roberta_like, tmp_path / "m.onnx")
    opts = EngineOptions(forward_batch=4, batch_tokenize=True)
    expected = CrossEncoderBackend(model, roberta_like, device="cpu").score_groups(GROUPS, opts)
    got = OnnxCrossEncoderBackend(tmp_path / "m.onnx", roberta_like).score_groups(GROUPS, opts)
    for a, b in zip(expected, got, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-4)


def test_onnx_cache_key_separates_colliding_slugs_and_configs() -> None:
    keys = {onnx_cache_key("a/b--c", "{}"), onnx_cache_key("a--b/c", "{}")}
    keys.add(onnx_cache_key("a/b--c", '{"layers": 2}'))
    assert len(keys) == 3


def test_publish_atomically_leaves_nothing_on_failure(tmp_path) -> None:  # type: ignore[no-untyped-def]
    dst = tmp_path / "m.onnx"

    def broken(tmp: Path) -> None:
        tmp.write_bytes(b"half")
        raise RuntimeError

    with pytest.raises(RuntimeError):
        publish_atomically(dst, broken)
    assert list(tmp_path.iterdir()) == []
    publish_atomically(dst, lambda tmp: tmp.write_bytes(b"ok"))
    assert dst.read_bytes() == b"ok"
    assert list(tmp_path.iterdir()) == [dst]


def test_concurrent_publishers_never_share_a_temp_file(tmp_path) -> None:  # type: ignore[no-untyped-def]
    dst, seen = tmp_path / "m.onnx", []

    def inner(tmp: Path) -> None:
        seen.append(tmp)
        tmp.write_bytes(b"inner")

    def outer(tmp: Path) -> None:
        seen.append(tmp)
        tmp.write_bytes(b"outer-partial")
        # a second writer misses the same cache entry while the first is still writing
        publish_atomically(dst, inner)
        assert tmp.read_bytes() == b"outer-partial"
        tmp.write_bytes(b"outer")

    publish_atomically(dst, outer)
    assert seen[0] != seen[1]
    assert dst.read_bytes() == b"outer"
    assert list(tmp_path.iterdir()) == [dst]
