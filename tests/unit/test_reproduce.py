"""The reproduce driver routes each complete run to its report and skips incomplete ones."""

from __future__ import annotations

from typing import TYPE_CHECKING

from analysis.reproduce import plan

if TYPE_CHECKING:
    from pathlib import Path


def _run(root: Path, name: str, *files: str) -> Path:
    run = root / name / "20260101T000000Z"
    run.mkdir(parents=True)
    for f in files:
        (run / f).write_text("x", encoding="utf-8")
    return run


def test_routes_complete_runs_and_skips_partial(tmp_path: Path) -> None:
    neg = _run(tmp_path, "m2-negatives", "training.json", "timings.json", "seed_spread.csv",
               "per_query.parquet", "summary.csv", "pairwise.csv")  # fmt: skip
    m5 = _run(tmp_path, "m5-compression-gpu", "throughput.csv", "quality.csv", "latency.csv",
              "workload.json")  # fmt: skip
    _run(tmp_path, "m4-serving-cpu", "throughput.csv", "quality.csv", "workload.json")  # no latency
    _run(tmp_path, "m6-e2e-gpu", "summary.csv")  # stopped before offline.json
    _run(tmp_path, "m3-serving-minilm-gpu", "throughput.csv")  # stopped before quality.csv
    jobs = plan(tmp_path)
    assert (neg, "analysis.training_report", ()) in jobs
    assert (neg, "analysis.retrieval_tables", ()) in jobs
    assert (m5, "analysis.serving_report", ("--pareto",)) in jobs
    assert len(jobs) == 3
