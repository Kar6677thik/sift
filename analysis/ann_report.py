"""Recall/QPS table and plot for an ANN sweep result directory.

Usage: ``uv run --group analysis python -m analysis.ann_report results/<exp>/<ts>``.
Writes ``tables.md`` and ``recall_qps.png`` next to the raw data.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from analysis._common import fmt_spread, load_json, md_table

MIB = 1024 * 1024
LAT_COLS = ("lat_p50_ms", "lat_p95_ms", "lat_p99_ms")
ANN_DEFAULT_K = 100  # AnnExperiment.k default, for runs whose config left it implicit


def sweep_table(sweep: pd.DataFrame, build: pd.DataFrame) -> str:
    """One row per (index, search parameter): medians over repetitions, with QPS spread."""
    mem = {str(r["index"]): r for r in build.to_dict("records")}
    rows = []
    for (index, param), g in sweep.groupby(["index", "param"], sort=False):
        b = mem[str(index)]
        lat = " / ".join(f"{float(g[c].median()):.3f}" for c in LAT_COLS)
        rows.append([
            str(index), str(param), f"{g['recall@10'].median():.4f}",
            fmt_spread(g.qps_batch, 0), lat,
            f"{float(b['memory_bytes']) / MIB:.0f}", f"{float(b['build_s']):.1f}",
        ])  # fmt: skip
    header = ["index", "efSearch / nprobe", "recall@10 vs exact", "batch QPS median [min–max]",
              "single-query p50/p95/p99 ms", "serialized MiB", "build s"]  # fmt: skip
    return md_table(header, rows)


def _depth(res: Path, timings: dict[str, Any]) -> int:
    """Search depth k: recorded in timings.json since it was added, else the run's config."""
    if "k" in timings:
        return int(timings["k"])
    cfg = yaml.safe_load((res / "config.yaml").read_text(encoding="utf-8"))
    return int(cfg.get("k", ANN_DEFAULT_K))


def plot(sweep: pd.DataFrame, path: Path) -> None:
    """Recall@10 against batch QPS, one line per index."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    med = sweep.groupby(["index", "param"], sort=False)[["recall@10", "qps_batch"]].median()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for index, g in med.groupby(level=0, sort=False):
        ax.plot(g["recall@10"], g.qps_batch, marker="o", label=str(index))
    ax.set_yscale("log")
    ax.set_xlabel("recall@10 against exact search")
    ax.set_ylabel("queries / s (batched), log scale")
    ax.grid(visible=True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    res: Path = parser.parse_args().result
    sweep = pd.read_csv(res / "sweep.csv")
    build = pd.read_csv(res / "build.csv")
    t = load_json(res / "timings.json")
    plot(sweep, res / "recall_qps.png")
    text = "\n".join([
        f"# {res.parent.name} ({res.name})", "",
        (f"Items: {t['items']}, queries: {t['queries']}, catalogue embedding: "
         f"{t['embed_catalogue_s']:.0f} s"), "",
        (f"Every search returns the top {_depth(res, t)}; recall@10 uses its first 10. Batch QPS "
         f"uses {int(sweep.threads.iloc[0])} threads, single-query latency 1 thread. Size is the "
         "serialized index (`faiss.serialize_index`), not resident memory."), "",
        sweep_table(sweep, build), "",
        "![recall vs QPS](recall_qps.png)",
    ]) + "\n"  # fmt: skip
    (res / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
