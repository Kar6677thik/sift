"""Regenerate every committed table and plot from the raw results in ``results/``.

Each run directory is ``results/<experiment>/<timestamp>/``. The experiment name picks the
report, so a new run needs no edit here as long as it keeps its experiment's name prefix.

Usage: ``uv run --group analysis python -m analysis.reproduce [results-dir]``
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# (experiment-name prefix, report module, extra args, every input the report reads). A run
# missing any input stopped early and is skipped rather than failing the whole regeneration.
REPORT_TIMEOUT_S = 600  # a report reads a few MB; minutes means it is stuck
RETRIEVAL = ("summary.csv", "pairwise.csv", "timings.json")
SERVING = ("throughput.csv", "quality.csv", "latency.csv", "workload.json")
ROUTES: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("m1-", "analysis.retrieval_tables", (), RETRIEVAL),
    ("m2-ann", "analysis.ann_report", (), ("sweep.csv", "build.csv", "timings.json")),
    ("m2-negatives", "analysis.training_report", (),
     ("training.json", "timings.json", "seed_spread.csv", "per_query.parquet")),
    ("m2-negatives", "analysis.retrieval_tables", (), RETRIEVAL),
    ("m3-", "analysis.serving_report", (), SERVING),
    ("m4-", "analysis.serving_report", (), SERVING),
    ("m5-", "analysis.serving_report", ("--pareto",), SERVING),
    ("m6-", "analysis.e2e_report", (), ("summary.csv", "offline.json")),
)  # fmt: skip


def plan(root: Path) -> list[tuple[Path, str, tuple[str, ...]]]:
    """Every (run directory, report module, args) to execute, in a stable order."""
    jobs = []
    for run in sorted(p for p in root.glob("*/*") if p.is_dir()):
        if _linked(run):  # reports write into the run dir: never follow a link out of the tree
            continue
        for prefix, module, extra, needs in ROUTES:
            if run.parent.name.startswith(prefix) and all((run / f).is_file() for f in needs):
                args = extra
                if "--pareto" in extra and not _priced(run):  # the plot's x axis is cost
                    args = tuple(a for a in extra if a != "--pareto")
                jobs.append((run, module, args))
    return jobs


def _linked(run: Path) -> bool:
    """The run is unsafe to write into: a link, a non-regular entry, or unreadable."""
    try:
        if run.is_symlink() or run.parent.is_symlink():
            return True
        # only plain, singly linked files: no links, pipes, devices or nested dirs to write through
        return any(f.is_symlink() or not f.is_file() or f.stat().st_nlink > 1
                   for f in run.iterdir())  # fmt: skip
    except OSError:  # unreadable: skip this run, keep the others
        return True


def _priced(run: Path) -> bool:
    """The serving run recorded a positive hourly cost (needed for the Pareto plot)."""
    try:
        work = json.loads((run / "workload.json").read_text(encoding="utf-8"))
        return float(work.get("hourly_cost_usd", 0.0)) > 0
    except Exception:  # noqa: BLE001 - any unreadable file: the report itself reports it
        return False


def main() -> None:
    """CLI entry point: run each report and fail if any of them fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results"))
    jobs = plan(parser.parse_args().root)
    failed = []
    for run, module, extra in jobs:
        cmd = [sys.executable, "-m", module, str(run), *extra]
        try:
            done = subprocess.run(cmd, check=False, capture_output=True, text=True,  # noqa: S603
                                  timeout=REPORT_TIMEOUT_S)  # fmt: skip
        except subprocess.TimeoutExpired:
            sys.stdout.write(f"{module} {run}: FAILED (timeout after {REPORT_TIMEOUT_S} s)\n")
            failed.append(run)
            continue
        status = "ok" if done.returncode == 0 else f"FAILED ({done.returncode})"
        sys.stdout.write(f"{module} {run}: {status}\n")
        if done.returncode:
            sys.stderr.write(done.stderr)
            failed.append(run)
    sys.stdout.write(f"{len(jobs) - len(failed)}/{len(jobs)} reports regenerated\n")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
