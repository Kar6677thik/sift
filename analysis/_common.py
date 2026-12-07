"""Shared helpers for the analysis scripts (all read raw result files; nothing is hand-typed)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd


def spread(values: pd.Series) -> tuple[float, float, float]:
    """Median, min and max over repetitions."""
    return float(values.median()), float(values.min()), float(values.max())


def fmt_spread(values: pd.Series, digits: int = 1) -> str:
    """``median [min–max]`` over repetitions."""
    m, lo, hi = spread(values)
    return f"{m:.{digits}f} [{lo:.{digits}f}–{hi:.{digits}f}]"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    """A GitHub Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON object."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
