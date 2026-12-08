"""Tables (and, with ``--pareto``, a quality/cost plot) for a serving result directory.

Usage: ``uv run --group analysis python -m analysis.serving_report results/<exp>/<ts> [--pareto]``.
Writes ``tables.md`` (and ``pareto.png``) next to the raw data.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
import yaml

from analysis._common import fmt_spread, load_json, md_table
from sift.domain import stats

SECONDS_PER_HOUR = 3600
PAIRS_PER_COST_UNIT = 1_000_000
LAT_COLS = ("lat_p50_ms", "lat_p95_ms", "lat_p99_ms")
ALPHA = 0.05  # ADR-0003 significance level (Holm-adjusted)


SIG_FIGS = 3


def _digits(value: float) -> int:
    """Decimals for three significant figures, so slow CPU rows (< 1 pair/s) do not print 0."""
    return max(0, SIG_FIGS - 1 - math.floor(math.log10(value))) if value > 0 else 0


def _cost_per_m(items_per_s: float, hourly_usd: float) -> float:
    return hourly_usd / (items_per_s * SECONDS_PER_HOUR) * PAIRS_PER_COST_UNIT


def throughput_table(thr: pd.DataFrame, quality: pd.DataFrame, hourly_usd: float) -> str:
    """Closed-loop throughput, latency under that load, GC and quality per config."""
    q = {str(r["config"]): r for r in quality.to_dict("records")}
    medians = thr.groupby("config", sort=False).items_per_s.median()
    base, base_name = float(medians.iloc[0]), str(medians.index[0])
    rows = []
    for name, g in thr.groupby("config", sort=False):
        med = float(g.items_per_s.median())
        qr = q[str(name)]
        diff, lo, hi = (float(qr[k]) for k in ("diff_vs_base", "ci_low", "ci_high"))
        # the reference row by name: a zero mean difference can still have a nonzero CI
        delta = "—" if str(name) == base_name else f"{diff:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        lat = " / ".join(f"{float(g[c].median()):.1f}" for c in LAT_COLS)
        text = str(g["text"].iloc[0]) if "text" in g else "full"
        rows.append([
            str(name), text, fmt_spread(g.items_per_s, _digits(med)), f"{med / base:.2f}×",
            f"{_cost_per_m(med, hourly_usd):.3f}" if hourly_usd else "—", lat,
            f"{g.gc_max_ms.median():.1f}", f"{float(qr['ndcg@10']):.4f}", delta,
        ])  # fmt: skip
    header = ["config", "text", "pairs/s median [min–max]", "vs first", "$ / 1M pairs",
              "closed-loop p50/p95/p99 ms", "median per-rep max GC pause ms", "NDCG@10",
              "Δ vs first [95% CI]"]  # fmt: skip
    return md_table(header, rows)


def pairwise_quality(per_query: pd.DataFrame, seed: int) -> str:
    """NDCG@10 for every pair of configs, Holm-adjusted over all pairs (ADR-0003's family).

    Pairs whose per-query scores are identical (p = 1) still count in the family but are not
    listed, so the table shows only pairs that differ at all.
    """
    configs = [c for c in per_query.columns if c != "query_id"]
    rows: list[tuple[str, str, stats.PairedComparison]] = []
    for i, a in enumerate(configs):
        for b in configs[i + 1 :]:
            xa, xb = per_query[a].tolist(), per_query[b].tolist()
            rows.append((a, b, stats.compare(xa, xb, seed=seed)))
    adjusted = stats.holm([c.p_value for _, _, c in rows])
    lines = [
        f"{len(rows)} pairs in the Holm family; pairs with identical per-query scores omitted.",
        "",
        "| B vs A | B − A | 95% CI | p | p (Holm) |",
        "|---|---|---|---|---|",
    ]
    for (a, b, c), ph in zip(rows, adjusted, strict=True):
        if c.diff == 0 and c.ci_low == 0 and c.ci_high == 0:
            continue
        mark = " *" if ph < ALPHA else ""
        lines.append(f"| {b} vs {a} | {c.diff:+.4f}{mark} | [{c.ci_low:+.4f}, {c.ci_high:+.4f}] | "
                     f"{c.p_value:.4f} | {ph:.4f} |")  # fmt: skip
    lines += ["", "`*` Holm-adjusted p < 0.05 (paired randomisation test)."]
    return "\n".join(lines)


def latency_table(lat: pd.DataFrame) -> str:
    """Open-loop latency at fixed arrival rates (median over repetitions)."""
    rows = []
    for (point, name), g in lat.groupby(["point", "config"], sort=False):
        rows.append([
            str(point), str(name), f"{g.rps.iloc[0]:.1f}",
            f"{g.lat_p50_ms.median():.1f}", f"{g.lat_p95_ms.median():.1f}",
            f"{g.lat_p99_ms.median():.1f}", fmt_spread(g.lat_p99_ms),
            f"{int(g.completed.min())}–{int(g.completed.max())}",
            str(int(g.rejected.sum())), f"{g.gc_p99_ms.median():.2f}",
        ])  # fmt: skip
    header = ["point", "config", "req/s", "p50 ms", "p95 ms", "p99 ms", "p99 [min–max]",
              "completed per rep", "rejected (all reps)", "GC pause p99 ms"]  # fmt: skip
    return md_table(header, rows)


def pareto(thr: pd.DataFrame, quality: pd.DataFrame, hourly_usd: float, path: Path) -> None:
    """NDCG@10 against $/1M pairs; context-compression rows and model rows are styled apart."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    med = thr.groupby("config", sort=False).agg(ips=("items_per_s", "median"),
                                                text=("text", "first"))  # fmt: skip
    df = med.join(quality.set_index("config"))
    df["cost"] = [_cost_per_m(v, hourly_usd) for v in df.ips]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for is_ctx, marker, label in [(True, "o", "context compression"), (False, "s", "model")]:
        sub = df[(df.text != "full") == is_ctx]
        ax.scatter(sub.cost, sub["ndcg@10"], marker=marker, label=label)
        for name, r in sub.iterrows():
            ax.annotate(str(name), (r.cost, r["ndcg@10"]), fontsize=7,
                        xytext=(4, 3), textcoords="offset points")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("$ per 1M (query, item) pairs, log scale")
    ax.set_ylabel("NDCG@10 (judged pool, reranked)")
    ax.grid(visible=True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--pareto", action="store_true")
    args = parser.parse_args()
    res: Path = args.result
    thr = pd.read_csv(res / "throughput.csv")
    quality = pd.read_csv(res / "quality.csv")
    work = load_json(res / "workload.json")
    hourly = float(work.get("hourly_cost_usd", 0.0))
    if args.pareto and hourly <= 0:  # the plot's x axis is cost on a log scale
        parser.error("--pareto needs a positive hourly_cost_usd in workload.json")
    parts = [f"# {res.parent.name} ({res.name})", "",
             (f"Requests: {work['requests']}, pairs: {work['items']}, cost basis: "
              f"{work.get('hourly_cost_source') or 'none'}"), "",
             "## Throughput and quality", "", throughput_table(thr, quality, hourly)]  # fmt: skip
    per_query = res / "quality_per_query.parquet"
    if per_query.is_file():
        seed = int(yaml.safe_load((res / "config.yaml").read_text(encoding="utf-8")).get("seed", 0))
        parts += [
            "",
            "## NDCG@10: all pairs",
            "",
            pairwise_quality(pd.read_parquet(per_query), seed),
        ]
    try:
        lat = pd.read_csv(res / "latency.csv")
    except pd.errors.EmptyDataError:
        lat = pd.DataFrame()
    if len(lat):
        parts += ["", "## Open-loop latency", "", latency_table(lat)]
    words = work.get("mean_words_per_item", {})
    if words:
        rows = [[k, f"{v:.1f}", f"{work.get('offline_compression_s', {}).get(k, 0.0):.0f}"]
                for k, v in words.items()]  # fmt: skip
        parts += ["", "## Item text variants", "",
                  md_table(["variant", "mean words / item", "offline cost s"], rows)]  # fmt: skip
    if args.pareto:
        pareto(thr, quality, hourly, res / "pareto.png")
        parts += ["", "![pareto](pareto.png)"]
    text = "\n".join(parts) + "\n"
    (res / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
