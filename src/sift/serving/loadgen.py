"""In-process load generation against a ``RerankEngine``.

- Closed loop (fixed concurrency) measures peak throughput.
- Open loop (Poisson arrivals at a fixed rate) measures latency without hiding queueing: a
  request's clock starts at its *scheduled* arrival time, so a slow server cannot slow the
  generator down (no coordinated omission).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from sift.domain.errors import OverloadedError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sift.serving.backends import Group
    from sift.serving.engine import RerankEngine


@dataclass
class LoadResult:
    """Raw per-request observations of one load run."""

    latencies_ms: list[float] = field(default_factory=list)
    items: int = 0
    rejected: int = 0
    wall_s: float = 0.0
    scores: dict[int, list[float]] = field(default_factory=dict)

    @property
    def items_per_s(self) -> float:
        """Scored items per wall-clock second."""
        return self.items / self.wall_s if self.wall_s else 0.0


async def closed_loop(
    engine: RerankEngine, requests: Sequence[Group], concurrency: int
) -> LoadResult:
    """Send every request with ``concurrency`` in flight; return throughput and latencies."""
    result = LoadResult()
    cursor = iter(range(len(requests)))

    async def worker() -> None:
        for i in cursor:
            q, docs = requests[i]
            t0 = time.perf_counter()
            result.scores[i] = await engine.score(q, docs)
            result.latencies_ms.append((time.perf_counter() - t0) * 1e3)
            result.items += len(docs)

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    result.wall_s = time.perf_counter() - t0
    return result


async def open_loop(
    engine: RerankEngine,
    requests: Sequence[Group],
    *,
    rps: float,
    duration_s: float,
    seed: int,
) -> LoadResult:
    """Poisson arrivals at ``rps`` for ``duration_s``, cycling through ``requests``."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / rps, size=int(rps * duration_s * 1.5) + 16)
    arrivals = np.cumsum(gaps)
    arrivals = arrivals[arrivals < duration_s]
    result = LoadResult()
    start = time.perf_counter()

    async def one(i: int, at: float) -> None:
        q, docs = requests[i % len(requests)]
        try:
            await engine.score(q, docs)
        except OverloadedError:
            result.rejected += 1
            return
        result.latencies_ms.append((time.perf_counter() - (start + at)) * 1e3)
        result.items += len(docs)

    tasks = []
    for i, at in enumerate(arrivals):
        delay = start + float(at) - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(one(i, float(at))))
    # the observation window is the full schedule, even if the last arrival is early
    remaining = start + duration_s - time.perf_counter()
    if remaining > 0:
        await asyncio.sleep(remaining)
    await asyncio.gather(*tasks)
    result.wall_s = time.perf_counter() - start
    return result
