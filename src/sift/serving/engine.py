"""Asynchronous reranker engine: admission, optional cross-request micro-batching, one worker.

The model runs on a single worker thread (one forward pass in flight, as on one GPU stream);
the event loop only queues requests and resolves futures, so it never blocks on the model.
"""

from __future__ import annotations

import asyncio
import contextlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sift.domain.errors import DependencyUnavailableError, InvalidInputError, OverloadedError
from sift.serving.gc_monitor import freeze_after_warmup, unfreeze

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sift.serving.backends import Group, ScoringBackend
    from sift.serving.options import EngineOptions


@dataclass
class _Pending:
    query: str
    docs: Sequence[str]
    future: asyncio.Future[list[float]]


@dataclass
class EngineStats:
    """Counters for metrics and benchmark diagnostics."""

    batches: int = 0
    pairs: int = 0
    batch_sizes: list[int] = field(default_factory=list)


class RerankEngine:
    """Scores (query, documents) requests with the configured optimisations."""

    def __init__(
        self,
        backend: ScoringBackend,
        options: EngineOptions,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.backend = backend
        self.options = options
        self.stats = EngineStats()
        self._clock = clock
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rerank")
        self._queue: asyncio.Queue[_Pending] | None = None
        self._in_flight = 0
        self._task: asyncio.Task[None] | None = None

    def _now(self) -> float:
        return self._clock() if self._clock else asyncio.get_running_loop().time()

    async def start(self, warmup: Sequence[Group] = ()) -> None:
        """Warm up (compile kernels, allocate), optionally freeze the GC, start the batcher."""
        loop = asyncio.get_running_loop()
        if warmup:
            await loop.run_in_executor(
                self._executor, self.backend.score_groups, list(warmup), self.options
            )
        if self.options.gc_freeze:
            freeze_after_warmup()
        if self.options.micro_batch:
            self._queue = asyncio.Queue(maxsize=self.options.queue_size)
            self._task = asyncio.create_task(self._batch_loop(), name="rerank-batcher")

    async def stop(self) -> None:
        """Stop the batcher, fail queued requests, release the worker, undo the GC freeze."""
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._queue is not None:
            while not self._queue.empty():
                p = self._queue.get_nowait()
                if not p.future.done():
                    p.future.set_exception(DependencyUnavailableError("engine stopped"))
        self._executor.shutdown(wait=True)
        if self.options.gc_freeze:
            unfreeze()

    async def score(self, query: str, docs: Sequence[str]) -> list[float]:
        """Scores aligned with ``docs``; raises ``OverloadedError`` when the queue is full."""
        if not query.strip():
            msg = "query must not be empty"
            raise InvalidInputError(msg)
        if not docs:
            return []
        if self._queue is None:
            if self._in_flight >= self.options.queue_size:
                msg = "rerank queue is full"
                raise OverloadedError(msg)
            self._in_flight += 1
            try:
                result = await asyncio.get_running_loop().run_in_executor(
                    self._executor, self._run, [(query, list(docs))]
                )
            finally:
                self._in_flight -= 1
            return result[0]
        future: asyncio.Future[list[float]] = asyncio.get_running_loop().create_future()
        try:
            self._queue.put_nowait(_Pending(query, docs, future))
        except asyncio.QueueFull as exc:
            msg = "rerank queue is full"
            raise OverloadedError(msg) from exc
        return await future

    def _run(self, groups: Sequence[Group]) -> list[list[float]]:
        self.stats.batches += 1
        n = sum(len(d) for _, d in groups)
        self.stats.pairs += n
        self.stats.batch_sizes.append(n)
        return self.backend.score_groups(groups, self.options)

    async def _batch_loop(self) -> None:
        assert self._queue is not None  # noqa: S101 - set in start()
        loop = asyncio.get_running_loop()
        while True:
            first = await self._queue.get()
            batch = [first]
            pairs = len(first.docs)
            deadline = self._now() + self.options.max_wait_ms / 1e3
            while pairs < self.options.max_batch_pairs:
                timeout = deadline - self._now()
                if timeout <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout)
                except TimeoutError:
                    break
                batch.append(nxt)
                pairs += len(nxt.docs)
            try:
                results = await loop.run_in_executor(
                    self._executor, self._run, [(p.query, list(p.docs)) for p in batch]
                )
            except Exception as exc:  # noqa: BLE001 - propagated to every waiting caller
                for p in batch:
                    if not p.future.done():
                        p.future.set_exception(exc)
                continue
            for p, r in zip(batch, results, strict=True):
                if not p.future.done():
                    p.future.set_result(r)
