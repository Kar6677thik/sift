"""Matched-rerank tables skip metrics that are undefined for every query instead of failing."""

from __future__ import annotations

import pandas as pd

from analysis.training_report import matched_rerank


def test_split_without_exact_items_keeps_ndcg_and_omits_mrr() -> None:
    rows = [
        {"split": "dev", "run": run, "query_id": f"q{i}", "ndcg@10": score + i / 10,
         "mrr@10": 0.0, "n_exact": 0.0}
        for run, score in (("m", 0.1), ("m+rerank", 0.3))
        for i in range(4)
    ]  # fmt: skip
    table = matched_rerank(pd.DataFrame(rows), "dev")
    assert "| m | ndcg@10 |" in table
    assert "mrr@10" not in table
