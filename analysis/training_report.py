"""M2 negative-sampling report: training cost, seed spread and a matched-seed rerank check.

Usage: ``uv run python -m analysis.training_report results/m2-negatives/<ts>``.
Writes ``training.md`` next to the raw data and prints it. ``retrieval_tables.py`` on the same
directory gives the seed-averaged paired tests; this script adds what those tables cannot show.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis._common import load_json, md_table
from sift.domain.stats import compare, holm

RERANK_SUFFIX = "+rerank"
METRICS = ["ndcg@10", "mrr@10", "recall@100"]
# metrics defined only for queries with an Exact item (matches evaluate.summarise)
NEEDS_EXACT = {"recall@100", "recall@500", "mrr@10"}
# reranking permutes the top-100, so recall@100 cannot change: test only the top-heavy metrics
RERANK_METRICS = ["ndcg@10", "mrr@10"]
SEED = 1234
ALPHA = 0.05


def cost_table(stats: dict[str, Any]) -> str:
    """Per strategy: training seconds and examples (median over seeds), fallback rate."""
    runs = pd.DataFrame.from_dict(dict(stats["strategies"]), orient="index")
    runs["strategy"] = [name.split("@")[0] for name in runs.index]
    rows = []
    for strategy, g in runs.groupby("strategy", sort=False):
        fb = g["fallback_rate"].dropna()
        rows.append([
            str(strategy), str(len(g)), f"{g['train_s'].median():.0f}",
            f"{int(g['examples'].median())}",
            "n/a" if fb.empty else f"{fb.median():.3f}",
        ])  # fmt: skip
    return md_table(["strategy", "seeds", "train s (median)", "examples", "fallback rate"], rows)


def spread_table(spread: pd.DataFrame, split: str) -> str:
    """Across-seed mean ± std per strategy group (training-seed variation)."""
    s = spread[(spread.split == split) & spread.metric.isin(METRICS)]
    rows = []
    for group, g in s.groupby("group", sort=False):
        by = {r["metric"]: r for r in g.to_dict("records")}
        cells = [f"{by[m]['mean']:.4f} ± {by[m]['std']:.4f}" if m in by else "" for m in METRICS]
        rows.append([str(group), str(int(g["seeds"].iloc[0])), *cells])
    return md_table(["group", "seeds", *METRICS], rows)


def matched_rerank(pq: pd.DataFrame, split: str) -> str:
    """``<run>+rerank`` vs ``<run>`` on the same queries, so only the reranker differs."""
    p = pq[pq.split == split]
    reranked = sorted(r for r in p.run.unique() if r.endswith(RERANK_SUFFIX))
    tests = []
    for run in reranked:
        base = run.removesuffix(RERANK_SUFFIX)
        a = p[p.run == base].set_index("query_id")
        b = p[p.run == run].set_index("query_id").loc[a.index]
        for metric in RERANK_METRICS:
            keep = a["n_exact"] > 0 if metric in NEEDS_EXACT else np.ones(len(a), dtype=bool)
            if not keep.any():  # undefined for every query: omit the row, keep the report
                continue
            c = compare(a.loc[keep, metric].tolist(), b.loc[keep, metric].tolist(), seed=SEED)
            tests.append((base, metric, c))
    adjusted = holm([c.p_value for _, _, c in tests])
    rows = [
        [base, metric, f"{c.mean_a:.4f}", f"{c.mean_b:.4f}",
         f"{c.diff:+.4f}{' *' if p_adj < ALPHA else ''}",
         f"[{c.ci_low:+.4f}, {c.ci_high:+.4f}]", f"{p_adj:.4f}"]
        for (base, metric, c), p_adj in zip(tests, adjusted, strict=True)
    ]  # fmt: skip
    header = ["run", "metric", "first stage", "+rerank", "diff", "95% CI", "p (Holm)"]
    return md_table(header, rows)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    for needed in ("timings.json", "training.json"):  # both written last
        if not (args.result / needed).is_file():
            parser.error(f"{args.result} is incomplete (no {needed}); not a training result")
    stats = load_json(args.result / "training.json")
    spread = pd.read_csv(args.result / "seed_spread.csv")
    pq = pd.read_parquet(args.result / "per_query.parquet")
    parts = ["## Training cost\n\n" + cost_table(stats)]
    for split in spread.split.unique():
        parts.append(f"## {split}: across-seed mean ± std\n\n" + spread_table(spread, split))
        parts.append(f"## {split}: matched-seed rerank\n\n" + matched_rerank(pq, str(split)))
    text = (
        "\n\n".join(parts)
        + "\n\n`*` Holm-adjusted p < 0.05 (paired randomisation test). Recall and MRR"
        " exclude queries without an Exact item; a row is omitted when no query has one.\n"
    )
    (args.result / "training.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
