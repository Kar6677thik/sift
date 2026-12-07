"""Markdown tables for a retrieval result directory (summary + significance).

Usage: ``uv run python analysis/retrieval_tables.py results/<exp>/<ts> [--split test]``.
Writes ``tables.md`` next to the raw data and prints it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

METRICS = ["ndcg@10", "recall@100", "recall@500", "mrr@10"]
ALPHA = 0.05


def pairwise_table(df: pd.DataFrame, metric: str) -> str:
    """Every pair on one metric: diff, 95% CI, raw and Holm-adjusted p."""
    sub = df[df.metric == metric]
    lines = [
        f"| B vs A ({metric}) | A | B | B − A | 95% CI | p | p (Holm) |",
        "|---|---|---|---|---|---|---|",
    ]
    for rec in sub.to_dict("records"):
        v = {k: float(rec[k]) for k in ("mean_a", "mean_b", "diff", "ci_low", "ci_high",
                                         "p_value", "p_holm")}  # fmt: skip
        mark = " *" if v["p_holm"] < ALPHA else ""
        lines.append(
            f"| {rec['b']} vs {rec['a']} | {v['mean_a']:.4f} | {v['mean_b']:.4f} | "
            f"{v['diff']:+.4f}{mark} | [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] | "
            f"{v['p_value']:.4f} | {v['p_holm']:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    if not (args.result / "timings.json").is_file():  # written last: the completion record
        parser.error(f"{args.result} is incomplete (no timings.json); not a result")
    summary = pd.read_csv(args.result / "summary.csv")
    pairs = pd.read_csv(args.result / "pairwise.csv")
    parts: list[str] = []
    for split in summary.split.unique():
        s = summary[summary.split == split]
        s = s[["run", "queries", *[c for c in s.columns if c in METRICS]]]
        parts.append(f"## {split}\n\n{_plain_summary(s)}")
        sp = pairs[pairs.split == split]
        parts.extend(pairwise_table(sp, metric) for metric in sp.metric.unique())
    text = "\n\n".join(parts) + "\n\n`*` Holm-adjusted p < 0.05 (paired randomisation test).\n"
    (args.result / "tables.md").write_text(text, encoding="utf-8")
    print(text)


def _plain_summary(df: pd.DataFrame) -> str:
    cols = [c for c in METRICS if c in df.columns]
    lines = ["| run | queries | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        vals = " | ".join(f"{float(r[c]):.4f}" for c in cols)
        lines.append(f"| {r['run']} | {int(r['queries'])} | {vals} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
