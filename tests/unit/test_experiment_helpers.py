"""Pure helpers inside the experiment runners."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from sift.entrypoints.experiments.ann import ann_recall
from sift.entrypoints.experiments.config import AnnExperiment, RetrievalExperiment
from sift.entrypoints.experiments.retrieval import _group_seeds, _seed_spread


def test_ann_recall_ignores_missing_result_padding() -> None:
    truth = np.array([[0, 1, 2, -1, -1]])
    assert ann_recall(truth, truth) == 1.0
    assert ann_recall(np.array([[0, -1, -1, -1, -1]]), truth) == pytest.approx(1 / 3)


def test_ann_k_below_ten_is_rejected() -> None:
    with pytest.raises(ValidationError):
        AnnExperiment.model_validate({"name": "x", "k": 5, "indexes": []})


def test_seed_group_may_not_shadow_an_ungrouped_run() -> None:
    raw = {"name": "x", "retrievers": [
        {"name": "random", "kind": "bm25"},
        {"name": "random@s1", "kind": "bm25", "seed_group": "random"},
    ]}  # fmt: skip
    with pytest.raises(ValidationError, match="seed group"):
        RetrievalExperiment.model_validate(raw)


def test_group_seeds_handles_plus_in_names_and_rerank() -> None:
    def row(v: float) -> list[dict[str, float | str]]:
        return [{"query_id": "q", "ndcg@10": v}]

    per_run = {"d+v1": row(0.2), "d+v2": row(0.4), "d+v1+rerank": row(0.6), "bm25": row(0.1)}
    groups = {"d+v1": "tuned", "d+v2": "tuned"}
    out = _group_seeds(per_run, groups)
    assert set(out) == {"tuned", "tuned+rerank", "bm25"}
    assert out["tuned"][0]["ndcg@10"] == pytest.approx(0.3)


def test_seed_spread_is_per_group_and_metric() -> None:
    summary = [{"split": "dev", "run": f"a@s{i}", "queries": 10.0, "ndcg@10": v}
               for i, v in enumerate([0.1, 0.2, 0.3])]  # fmt: skip
    (row,) = _seed_spread("dev", summary, {f"a@s{i}": "a" for i in range(3)})
    assert row["group"] == "a"
    assert row["seeds"] == 3
    assert row["mean"] == pytest.approx(0.2)
    assert row["std"] == pytest.approx(0.1)
