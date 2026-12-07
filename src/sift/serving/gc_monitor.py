"""Garbage-collector pause recording and ``gc.freeze`` control.

CPython's cyclic GC stops the world; with many long-lived objects (model weights' Python
wrappers, tokenizer state, caches) a gen-2 collection can take long enough to show up in tail
latency. ``gc.freeze()`` moves everything alive at warm-up into a permanent generation the GC
never scans (LinkedIn reports removing 100-300 ms stalls this way).
"""

from __future__ import annotations

import gc
import time
from typing import Any, Self


class GcMonitor:
    """Records the duration and generation of every collection while installed."""

    def __init__(self) -> None:
        self.pauses_ms: list[float] = []
        self.generations: list[int] = []
        self._start = 0.0

    def _callback(self, phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            self._start = time.perf_counter()
        else:
            self.pauses_ms.append((time.perf_counter() - self._start) * 1e3)
            self.generations.append(int(info.get("generation", -1)))

    def __enter__(self) -> Self:
        gc.callbacks.append(self._callback)
        return self

    def __exit__(self, *exc: object) -> None:
        gc.callbacks.remove(self._callback)


def freeze_after_warmup() -> int:
    """Collect once, then freeze survivors; returns the number of frozen objects."""
    gc.collect()
    gc.freeze()
    return gc.get_freeze_count()


def unfreeze() -> None:
    """Undo :func:`freeze_after_warmup` (between benchmark configurations)."""
    gc.unfreeze()
    gc.collect()
