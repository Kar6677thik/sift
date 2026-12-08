"""Pure helpers inside the experiment runners."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from sift.entrypoints.experiments.ann import ann_recall
from sift.entrypoints.experiments.config import (
    AnnExperiment,
    RetrievalExperiment,
    TrainingExperiment,
)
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


def test_rerank_suffix_is_reserved() -> None:
    with pytest.raises(ValidationError, match="reserved suffix"):
        RetrievalExperiment.model_validate(
            {"name": "x", "retrievers": [{"name": "d+rerank", "kind": "bm25"}]}
        )


def test_reranked_seed_group_may_not_shadow_a_plain_run() -> None:
    raw = {"name": "x", "retrievers": [
        {"name": "abl+v", "kind": "bm25"},
        {"name": "abl@s1", "kind": "bm25", "seed_group": "abl+v"},
    ], "rerank": {"apply_to": ["abl@s1", "abl+v"]}}  # fmt: skip
    with pytest.raises(ValidationError, match="duplicate run names"):
        RetrievalExperiment.model_validate(raw)


def _training(**extra: object) -> dict[str, object]:
    return {"name": "t", "strategies": ["random"], "seeds": [1, 2],
            "evaluation": {"name": "e", "retrievers": [{"name": "bm25", "kind": "bm25"}]},
            **extra}  # fmt: skip


def test_training_plan_is_validated_before_training() -> None:
    with pytest.raises(ValidationError, match="repeated seeds"):
        TrainingExperiment.model_validate(_training(seeds=[1, 1]))
    clash = _training(
        evaluation={"name": "e", "retrievers": [{"name": "random@s1", "kind": "bm25"}]}
    )
    with pytest.raises(ValidationError, match="duplicate run names"):
        TrainingExperiment.model_validate(clash)


def test_training_plan_names_and_rerank_targets() -> None:
    exp = TrainingExperiment.model_validate(_training(evaluation={
        "name": "e", "retrievers": [{"name": "bm25", "kind": "bm25"}],
        "rerank": {"apply_to": ["bm25"]}}))  # fmt: skip
    plan = exp.planned_evaluation(lambda n, s: f"/m/{n}/{s}")
    assert [r.name for r in plan.retrievers] == ["bm25", "random@s1", "random@s2"]
    assert plan.rerank is not None
    assert plan.rerank.apply_to == ["bm25", "random@s1"]
    assert plan.retrievers[1].model == "/m/random/1"


def test_non_flat_index_needs_a_positive_sweep() -> None:
    with pytest.raises(ValidationError, match="positive"):
        AnnExperiment.model_validate({"name": "x", "indexes": [{"kind": "ivfpq"}]})
    AnnExperiment.model_validate({"name": "x", "indexes": [{"kind": "flat"}]})


def test_rerank_and_fuse_targets_must_exist() -> None:
    base = {"name": "x", "retrievers": [{"name": "bm25", "kind": "bm25"}]}
    with pytest.raises(ValidationError, match="name no retriever"):
        RetrievalExperiment.model_validate(base | {"rerank": {"apply_to": ["dense"]}})
    fuse = {"name": "x", "retrievers": [{"name": "h", "kind": "rrf", "fuse": ["bm25", "dense"]}]}
    with pytest.raises(ValidationError, match="name no retriever"):
        RetrievalExperiment.model_validate(fuse)
    with pytest.raises(ValidationError, match="name no retriever"):
        TrainingExperiment.model_validate(
            _training(evaluation=base | {"rerank": {"apply_to": ["z"]}})
        )


def test_fusion_inputs_must_be_declared_earlier() -> None:
    raw = {"name": "x", "retrievers": [
        {"name": "h", "kind": "rrf", "fuse": ["bm25"]},
        {"name": "bm25", "kind": "bm25"},
    ]}  # fmt: skip
    with pytest.raises(ValidationError, match="declared before"):
        RetrievalExperiment.model_validate(raw)


def test_closed_loop_concurrency_must_fit_the_queue() -> None:
    from sift.entrypoints.experiments.config import ServingExperiment  # noqa: PLC0415

    raw = {"name": "x", "concurrency": 8, "configs": [{"name": "a", "options": {"queue_size": 4}}]}
    with pytest.raises(ValidationError, match="queue_size 4 < concurrency 8"):
        ServingExperiment.model_validate(raw)


def test_sample_queries_is_seeded_and_keeps_judgements() -> None:
    from sift.application.dataset import QuerySet  # noqa: PLC0415
    from sift.domain.model import EsciLabel, Judgement  # noqa: PLC0415
    from sift.entrypoints.experiments.training import sample_queries  # noqa: PLC0415

    ids = [f"q{i}" for i in range(10)]
    qs = QuerySet(ids=ids, texts=[f"text {i}" for i in ids],
                  judgements=[Judgement(q, f"i{q}", EsciLabel.EXACT) for q in ids])  # fmt: skip
    a, b = sample_queries(qs, 4, seed=7), sample_queries(qs, 4, seed=7)
    assert list(a.ids) == list(b.ids)
    assert len(a) == 4
    assert {j.query_id for j in a.judgements} == set(a.ids)
    assert all(a.exact(q) == {f"i{q}"} for q in a.ids)
    assert sample_queries(qs, None, seed=7) is qs
    assert sample_queries(qs, 50, seed=7) is qs
