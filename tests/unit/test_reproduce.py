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
    m5 = _run(tmp_path, "m5-compression-gpu", "throughput.csv", "quality.csv", "latency.csv")
    (m5 / "workload.json").write_text('{"hourly_cost_usd": 0.19}', encoding="utf-8")
    _run(tmp_path, "m4-serving-cpu", "throughput.csv", "quality.csv", "workload.json")  # no latency
    _run(tmp_path, "m6-e2e-gpu", "summary.csv")  # stopped before offline.json
    _run(tmp_path, "m3-serving-minilm-gpu", "throughput.csv")  # stopped before quality.csv
    jobs = plan(tmp_path)
    assert (neg, "analysis.training_report", ()) in jobs
    assert (neg, "analysis.retrieval_tables", ()) in jobs
    assert (m5, "analysis.serving_report", ("--pareto",)) in jobs
    assert len(jobs) == 3


def test_unpriced_m5_run_skips_pareto(tmp_path: Path) -> None:
    run = _run(tmp_path, "m5-compression-gpu", "throughput.csv", "quality.csv", "latency.csv")
    (run / "workload.json").write_text('{"hourly_cost_usd": 0}', encoding="utf-8")
    assert plan(tmp_path) == [(run, "analysis.serving_report", ())]


def test_malformed_workload_does_not_stop_planning(tmp_path: Path) -> None:
    run = _run(tmp_path, "m5-compression-gpu", "throughput.csv", "quality.csv", "latency.csv")
    (run / "workload.json").write_text("{not json", encoding="utf-8")
    assert plan(tmp_path) == [(run, "analysis.serving_report", ())]


def test_hard_linked_file_skips_the_run(tmp_path: Path) -> None:
    run = _run(tmp_path, "m4-serving-cpu", "throughput.csv", "quality.csv", "latency.csv")
    (run / "workload.json").write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("keep", encoding="utf-8")
    (run / "tables.md").hardlink_to(outside)
    assert plan(tmp_path) == []


def test_nested_entry_skips_the_run(tmp_path: Path) -> None:
    run = _run(tmp_path, "m6-e2e-gpu", "summary.csv", "offline.json")
    (run / "tables.md").mkdir()  # not a regular file: a report must not write through it
    assert plan(tmp_path) == []
