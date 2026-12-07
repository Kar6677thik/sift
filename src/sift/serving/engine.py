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
        self._carry: _Pending | None = None  # taken from the queue but over the pair limit
        self._stopped = False
        self._froze = False
        self._started = False

    def _now(self) -> float:
        return self._clock() if self._clock else asyncio.get_running_loop().time()

    async def start(self, warmup: Sequence[Group] = ()) -> None:
        """Warm up (compile kernels, allocate), optionally freeze the GC, start the batcher.

        ``gc_freeze`` is a process-wide policy: the engine must be the only freeze owner in its
        process (the API server and the benchmark runners each run one at a time). ``stop()``
        is terminal; a stop that lands during warm-up makes this start fail without side effects.
        """
        loop = asyncio.get_running_loop()
        self._check_not_stopped()
        if self._started:  # a second start would orphan the first queue and batcher
            msg = "engine already started"
            raise InvalidInputError(msg)
        self._started = True
        if warmup:
            await loop.run_in_executor(
                self._executor, self.backend.score_groups, list(warmup), self.options
            )
        self._check_not_stopped()  # stop() may have run while warm-up was in the worker
        if self.options.gc_freeze:
            freeze_after_warmup()
            self._froze = True
        if self.options.micro_batch:
            self._queue = asyncio.Queue(maxsize=self.options.queue_size)
            self._task = asyncio.create_task(self._batch_loop(), name="rerank-batcher")

    def _check_not_stopped(self) -> None:
        if self._stopped:
            msg = "engine stopped"
            raise DependencyUnavailableError(msg)

    async def stop(self) -> None:
        """Stop the batcher, fail queued requests, release the worker, undo the GC freeze."""
        self._stopped = True  # score() rejects new requests from here on
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        pending = [self._carry] if self._carry is not None else []
        self._carry = None
        if self._queue is not None:
            while not self._queue.empty():
                pending.append(self._queue.get_nowait())
        _fail(pending, DependencyUnavailableError("engine stopped"))
        self._executor.shutdown(wait=True)
        if self._froze:  # only undo a freeze this engine made (warm-up may have failed first)
            unfreeze()
            self._froze = False

    async def score(self, query: str, docs: Sequence[str]) -> list[float]:
        """Scores aligned with ``docs``; raises ``OverloadedError`` when the queue is full."""
        if not query.strip():
            msg = "query must not be empty"
            raise InvalidInputError(msg)
        if not docs:
            return []
        self._check_not_stopped()
        if self._queue is None:
            if self._in_flight >= self.options.queue_size:
                msg = "rerank queue is full"
                raise OverloadedError(msg)
            self._in_flight += 1
            work = asyncio.get_running_loop().run_in_executor(
                self._executor, self._run, [(query, list(docs))]
            )
            # released when the executor finishes, not when a caller gives up: cancelled
            # callers must not let more work pile up than ``queue_size`` admits
            work.add_done_callback(self._release)
            result = await asyncio.shield(work)
            return result[0]
        future: asyncio.Future[list[float]] = asyncio.get_running_loop().create_future()
        try:
            self._queue.put_nowait(_Pending(query, docs, future))
        except asyncio.QueueFull as exc:
            msg = "rerank queue is full"
            raise OverloadedError(msg) from exc
        return await future

    def _release(self, _: object) -> None:
        self._in_flight -= 1

    def _run(self, groups: Sequence[Group]) -> list[list[float]]:
        self.stats.batches += 1
        n = sum(len(d) for _, d in groups)
        self.stats.pairs += n
        self.stats.batch_sizes.append(n)
        results = self.backend.score_groups(groups, self.options)
        if len(results) != len(groups) or any(
            len(r) != len(docs) for (_, docs), r in zip(groups, results, strict=False)
        ):  # raised in the worker, so every caller of this batch gets the error
            msg = "backend returned scores that do not align with the requests"
            raise DependencyUnavailableError(msg)
        return results

    async def _collect(self, queue: asyncio.Queue[_Pending], batch: list[_Pending]) -> None:
        """Fill ``batch`` for one window: up to ``max_batch_pairs`` or ``max_wait_ms``."""
        limit = self.options.max_batch_pairs
        first = self._carry or await queue.get()
        self._carry = None
        batch.append(first)
        pairs = len(first.docs)  # a single request above the limit runs alone
        deadline = self._now() + self.options.max_wait_ms / 1e3
        while pairs < limit:
            timeout = deadline - self._now()
            if timeout <= 0:
                return
            try:
                nxt = await asyncio.wait_for(queue.get(), timeout)
            except TimeoutError:
                return
            if nxt.future.done():  # caller gave up while queued: no one needs it
                continue
            if pairs + len(nxt.docs) > limit:
                self._carry = nxt  # first in the next batch, so order is kept
                return
            batch.append(nxt)
            pairs += len(nxt.docs)

    async def _batch_loop(self) -> None:
        assert self._queue is not None  # noqa: S101 - set in start()
        loop = asyncio.get_running_loop()
        while True:
            batch: list[_Pending] = []
            try:
                await self._collect(self._queue, batch)
                batch[:] = [p for p in batch if not p.future.done()]
                if not batch:
                    continue
                results = await loop.run_in_executor(
                    self._executor, self._run, [(p.query, list(p.docs)) for p in batch]
                )
            except asyncio.CancelledError:
                _fail(batch, DependencyUnavailableError("engine stopped"))
                raise
            except Exception as exc:  # noqa: BLE001 - propagated to every waiting caller
                _fail(batch, exc)
                continue
            for p, r in zip(batch, results, strict=True):
                if not p.future.done():
                    p.future.set_result(r)


def _fail(pending: Sequence[_Pending], exc: BaseException) -> None:
    for p in pending:
        if not p.future.done():
            p.future.set_exception(exc)
