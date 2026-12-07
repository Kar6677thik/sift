"""Hardware and software manifest written next to every raw result (CLAUDE.md §7)."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PACKAGES = (
    "torch", "transformers", "sentence-transformers", "faiss-cpu", "bm25s", "onnxruntime",
    "numpy", "fastapi", "uvicorn",
)  # fmt: skip
CMD_TIMEOUT_S = 20


def _run(cmd: list[str]) -> str:
    exe = shutil.which(cmd[0])
    if exe is None:
        return ""
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [exe, *cmd[1:]], capture_output=True, text=True, timeout=CMD_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip()


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def _ram_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        first = meminfo.read_text(encoding="utf-8").splitlines()[0]
        return round(int(first.split()[1]) / 1024**2, 1)
    return None


def _gpu() -> dict[str, Any]:
    try:
        import torch  # noqa: PLC0415 - optional at manifest time

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "name": props.name,
                "count": torch.cuda.device_count(),
                "memory_gb": round(props.total_memory / 1024**3, 1),
                "capability": f"{props.major}.{props.minor}",
                "cuda": torch.version.cuda,
            }
    except ImportError:
        pass
    return {}


def _versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


def environment_manifest() -> dict[str, Any]:
    """Everything needed to say where a number came from."""
    return {
        "git_commit": os.environ.get("SIFT_COMMIT") or _run(["git", "rev-parse", "HEAD"]),
        "argv": sys.argv,
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "gpu": _gpu(),
        "nvidia_driver": _run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        ),
        "packages": _versions(),
        "host": os.environ.get("SIFT_HOST_LABEL", "unknown"),
    }
