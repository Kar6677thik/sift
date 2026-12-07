"""Guards against silently wrong experiment inputs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from sift.adapters.cross_encoder import CrossEncoderScorer
from sift.domain.errors import ArtifactError
from sift.entrypoints.experiments.config import RetrievalExperiment


def test_duplicate_retriever_names_are_rejected() -> None:
    raw = {"name": "x", "retrievers": [{"name": "bm25", "kind": "bm25"},
                                       {"name": "bm25", "kind": "bm25"}]}  # fmt: skip
    with pytest.raises(ValidationError, match="duplicate retriever names"):
        RetrievalExperiment.model_validate(raw)


class _Model:
    def __init__(self, out: np.ndarray) -> None:
        self.out = out

    def predict(self, pairs: list[Any], **_: object) -> np.ndarray:
        return self.out[: len(pairs)]


def _scorer(out: np.ndarray) -> CrossEncoderScorer:
    s = CrossEncoderScorer.__new__(CrossEncoderScorer)
    s._model = _Model(out)  # noqa: SLF001
    s._batch = 8  # noqa: SLF001
    return s


def test_single_label_column_is_accepted() -> None:
    assert _scorer(np.array([[0.5], [1.5]])).score("q", ["a", "b"]) == [0.5, 1.5]


def test_multi_label_output_is_rejected() -> None:
    with pytest.raises(ArtifactError, match="3 labels"):
        _scorer(np.zeros((2, 3))).score("q", ["a", "b"])
