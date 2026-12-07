"""Result directories: ``results/<experiment>/<UTC timestamp>/`` with config and manifest."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from sift.adapters.environment import environment_manifest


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
    # unique temp name: concurrent writers never publish or delete each other's file
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
