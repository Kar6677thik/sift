"""Result directories: ``results/<experiment>/<UTC timestamp>/`` with config and manifest."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import yaml

from sift.adapters.environment import environment_manifest

if TYPE_CHECKING:
    from pathlib import Path


def new_result_dir(root: Path, experiment: str, config: dict[str, Any]) -> Path:
    """Create the directory and write ``config.yaml`` and ``manifest.json`` into it."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = root / experiment / stamp
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(out / "manifest.json", environment_manifest())
    return out


def write_json(path: Path, data: object) -> None:
    """Pretty, stable JSON, written atomically (temp file + rename) so readers never see half."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", "utf-8")
    tmp.replace(path)
