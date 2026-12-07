"""Regenerate every committed table and plot from the raw results in ``results/``.

Each run directory is ``results/<experiment>/<timestamp>/``. The experiment name picks the
report, so a new run needs no edit here as long as it keeps its experiment's name prefix.

Usage: ``uv run --group analysis python -m analysis.reproduce [results-dir]``
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# (experiment-name prefix, report module, extra args, file that marks the run as complete)
ROUTES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ("m1-", "analysis.retrieval_tables", (), "timings.json"),
    ("m2-ann", "analysis.ann_report", (), "timings.json"),
    ("m2-negatives", "analysis.training_report", (), "training.json"),
    ("m2-negatives", "analysis.retrieval_tables", (), "timings.json"),
    ("m3-", "analysis.serving_report", (), "throughput.csv"),
    ("m4-", "analysis.serving_report", (), "throughput.csv"),
    ("m5-", "analysis.serving_report", ("--pareto",), "throughput.csv"),
    ("m6-", "analysis.e2e_report", (), "summary.csv"),
)


def plan(root: Path) -> list[tuple[Path, str, tuple[str, ...]]]:
    """Every (run directory, report module, args) to execute, in a stable order."""
    jobs = []
    for run in sorted(p for p in root.glob("*/*") if p.is_dir()):
        for prefix, module, extra, marker in ROUTES:
            if run.parent.name.startswith(prefix) and (run / marker).is_file():
                jobs.append((run, module, extra))
    return jobs


def main() -> None:
    """CLI entry point: run each report and fail if any of them fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results"))
    jobs = plan(parser.parse_args().root)
    failed = []
    for run, module, extra in jobs:
        cmd = [sys.executable, "-m", module, str(run), *extra]
        done = subprocess.run(cmd, check=False, capture_output=True, text=True)  # noqa: S603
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
