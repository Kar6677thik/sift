"""The llm-summary variant reuses stored summaries instead of reloading the model."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from sift import bootstrap
from sift.adapters.artifact_store import FileArtifactStore
from sift.domain.text import ProductFields
from sift.entrypoints.experiments.serving import _texts

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pytest


class _FakeSummariser:
    loads = 0

    def __init__(self) -> None:
        type(self).loads += 1

    def summarise(self, docs: Sequence[str]) -> list[str]:
        return [d[:5] for d in docs]


def test_second_run_reads_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bootstrap, "summariser", lambda _model: _FakeSummariser())
    monkeypatch.setattr(bootstrap, "summariser_settings", lambda model: {"model": model})
    fields = {i: ProductFields(f"title {i}", "b", "c", "x", "y") for i in ("a", "b")}
    store = FileArtifactStore(tmp_path)
    exp: Any = SimpleNamespace(summariser="m")
    index = tmp_path / "summaries-index.json"
    first, cost = _texts("llm-summary", fields, exp, store, "d", index)
    again, cached_cost = _texts("llm-summary", fields, exp, store, "d", index)
    assert first == again
    assert _FakeSummariser.loads == 1
    assert cached_cost == cost  # the one-off cost recorded at generation
    _texts("llm-summary", fields | {"c": fields["a"]}, exp, store, "d", index)
    assert _FakeSummariser.loads == 2  # different items: a miss
