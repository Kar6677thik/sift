"""Framework failures inside generation surface as domain errors."""

from __future__ import annotations

import pytest

from sift.adapters.llm_summariser import LlmSummariser
from sift.domain.errors import DependencyUnavailableError


@pytest.mark.parametrize("error", [RuntimeError("CUDA out of memory"), ValueError("stop strings")])
def test_generation_errors_are_translated(error: Exception) -> None:
    summariser = object.__new__(LlmSummariser)  # no model download in a unit test

    def fail(_docs: object) -> list[str]:
        raise error

    summariser._summarise = fail  # type: ignore[method-assign, assignment]
    with pytest.raises(DependencyUnavailableError) as info:
        summariser.summarise(["doc"])
    assert info.value.__cause__ is error
