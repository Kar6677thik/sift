import asyncio
import gc
import threading
from collections.abc import Sequence

import pytest

from sift.domain.errors import InvalidInputError, OverloadedError
from sift.serving.backends import Group
from sift.serving.engine import RerankEngine
from sift.serving.gc_monitor import GcMonitor
from sift.serving.options import EngineOptions


class LenBackend:
    name = "len"

    def __init__(self, gate: threading.Event | None = None, fail: bool = False) -> None:
        self.calls: list[list[Group]] = []
        self.gate = gate
        self.fail = fail

    def score_groups(self, groups: Sequence[Group], opts: EngineOptions) -> list[list[float]]:
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail:
            msg = "boom"
            raise RuntimeError(msg)
        self.calls.append(list(groups))
        return [[float(len(d)) for d in docs] for _, docs in groups]


async def test_direct_mode_scores_each_request_alone() -> None:
    be = LenBackend()
    engine = RerankEngine(be, EngineOptions())
    await engine.start(warmup=[("w", ["x"])])
    out = await asyncio.gather(engine.score("q1", ["a", "bbb"]), engine.score("q2", ["cc"]))
    await engine.stop()
    assert list(out) == [[1.0, 3.0], [2.0]]
    assert len(be.calls) == 3  # warm-up + one per request


async def test_micro_batching_merges_concurrent_requests() -> None:
    be = LenBackend()
    engine = RerankEngine(be, EngineOptions(micro_batch=True, max_wait_ms=50))
    await engine.start()
    out = await asyncio.gather(*(engine.score(f"q{i}", ["ab"] * (i + 1)) for i in range(5)))
    await engine.stop()
    assert list(out) == [[2.0] * (i + 1) for i in range(5)]
    assert len(be.calls) == 1
    assert engine.stats.pairs == 15
    assert engine.stats.batch_sizes == [15]


async def test_window_closes_at_max_pairs() -> None:
    be = LenBackend()
    engine = RerankEngine(be, EngineOptions(micro_batch=True, max_wait_ms=200, max_batch_pairs=4))
    await engine.start()
    await asyncio.gather(*(engine.score(f"q{i}", ["a", "b"]) for i in range(4)))
    await engine.stop()
    assert [sum(len(d) for _, d in c) for c in be.calls] == [4, 4]


async def test_full_queue_rejects_and_errors_propagate() -> None:
    gate = threading.Event()
    be = LenBackend(gate=gate)
    engine = RerankEngine(be, EngineOptions(micro_batch=True, queue_size=1, max_wait_ms=0))
    await engine.start()
    first = asyncio.create_task(engine.score("q", ["a"]))
    await asyncio.sleep(0.05)  # batcher has taken `first` and is blocked in the backend
    second = asyncio.create_task(engine.score("q", ["b"]))
    await asyncio.sleep(0)
    with pytest.raises(OverloadedError):
        await engine.score("q", ["c"])
    gate.set()
    assert await first == [1.0]
    assert await second == [1.0]
    await engine.stop()

    failing = RerankEngine(LenBackend(fail=True), EngineOptions(micro_batch=True))
    await failing.start()
    with pytest.raises(RuntimeError):
        await failing.score("q", ["a"])
    await failing.stop()


async def test_input_validation() -> None:
    engine = RerankEngine(LenBackend(), EngineOptions())
    await engine.start()
    assert await engine.score("q", []) == []
    with pytest.raises(InvalidInputError):
        await engine.score(" ", ["a"])
    await engine.stop()


async def test_gc_freeze_is_undone_on_stop() -> None:
    engine = RerankEngine(LenBackend(), EngineOptions(gc_freeze=True))
    await engine.start()
    frozen = gc.get_freeze_count()
    assert frozen > 0
    await engine.stop()
    assert gc.get_freeze_count() < frozen


def test_gc_monitor_records_collections() -> None:
    with GcMonitor() as mon:
        gc.collect()
    assert mon.pauses_ms
    assert mon.generations[-1] == 2


async def test_direct_mode_is_bounded_too() -> None:
    gate = threading.Event()
    engine = RerankEngine(LenBackend(gate=gate), EngineOptions(queue_size=1))
    await engine.start()
    first = asyncio.create_task(engine.score("q", ["a"]))
    await asyncio.sleep(0.01)
    with pytest.raises(OverloadedError):
        await engine.score("q", ["b"])
    gate.set()
    assert await first == [1.0]
    await engine.stop()
