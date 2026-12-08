"""Tables for an end-to-end ``/search`` load-test result directory.

Usage: ``uv run python -m analysis.e2e_report results/<exp>/<ts>``.
Writes ``tables.md`` next to the raw data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from analysis._common import fmt_spread, load_json, md_table

STAGES = ["encode", "ann", "bm25", "fusion", "rerank", "total"]


def _ms(g: pd.DataFrame, col: str, digits: int = 1) -> str:
    """Median over repetitions, or a dash when no request succeeded (or the stage never ran)."""
    if col not in g or g[col].isna().all():
        return "—"
    return f"{g[col].median():.{digits}f}"


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    res: Path = parser.parse_args().result
    s = pd.read_csv(res / "summary.csv")
    off = load_json(res / "offline.json")
    rows = []
    for rps, g in s.groupby("rps"):
        rows.append([
            str(rps), str(int(g.sent.sum())), str(int(g.errors.sum())),
            str(int(g.degraded.sum())), *(_ms(g, f"latency_ms_p{p}") for p in (50, 95, 99)),
            fmt_spread(g.latency_ms_p99)
            if "latency_ms_p99" in g and g.latency_ms_p99.notna().any() else "—",
        ])  # fmt: skip
    client = md_table(["offered req/s", "sent", "errors", "degraded", "p50 ms", "p95 ms",
                       "p99 ms", "p99 [min–max]"], rows)  # fmt: skip
    srows = []
    for rps, g in s.groupby("rps"):
        cells = [str(rps)]
        for st in STAGES:
            col = f"stage_{st}_ms_p50"
            cells.append(f"{_ms(g, col, 2)} / {_ms(g, f'stage_{st}_ms_p99', 2)}")
        srows.append(cells)
    stages = md_table(["offered req/s", *[f"{st} p50/p99 ms" for st in STAGES]], srows)
    text = "\n".join([
        f"# {res.parent.name} ({res.name})", "",
        (f"Offline index build: {off['items']} items, embed {off['embed_s']:.0f} s, "
         f"index {off['index_s']:.0f} s."), "",
        "## Client-side latency (open loop, from scheduled arrival)", "",
        ("Latency percentiles cover HTTP 200 responses only and are computed per "
         "repetition; p50/p95/p99 show the median over repetitions and p99 [min–max] its "
         "range. sent, errors and degraded are totals over all repetitions."), "",
        client, "",
        "## Server-side stage timings", "", stages,
    ]) + "\n"  # fmt: skip
    (res / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
