import asyncio
import gc
import threading
from collections.abc import Sequence

import pytest

from sift.domain.errors import DependencyUnavailableError, InvalidInputError, OverloadedError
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


MICRO = EngineOptions(forward_batch=8, micro_batch=True, max_batch_pairs=4, max_wait_ms=50)


async def test_a_request_that_would_exceed_the_pair_limit_waits_for_the_next_batch() -> None:
    backend = LenBackend()
    engine = RerankEngine(backend, MICRO)
    await engine.start()
    got = await asyncio.gather(*(engine.score("q", ["a", "bb", "ccc"]) for _ in range(2)))
    await engine.stop()
    assert got == [[1.0, 2.0, 3.0]] * 2
    assert [sum(len(d) for _, d in call) for call in backend.calls] == [3, 3]


async def test_stop_fails_held_requests_and_rejects_new_ones() -> None:
    gate = threading.Event()
    engine = RerankEngine(LenBackend(gate), MICRO)
    await engine.start()
    held = asyncio.create_task(engine.score("q", ["a"]))
    await asyncio.sleep(0.1)  # the batcher has taken it and is blocked in the backend
    stopping = asyncio.create_task(engine.stop())
    await asyncio.sleep(0.05)
    gate.set()
    await stopping
    with pytest.raises(DependencyUnavailableError):
        await held
    with pytest.raises(DependencyUnavailableError):
        await engine.score("q", ["a"])


async def test_cancelled_callers_keep_admission_until_the_work_finishes() -> None:
    gate = threading.Event()
    engine = RerankEngine(LenBackend(gate), EngineOptions(queue_size=1))
    await engine.start()
    first = asyncio.create_task(engine.score("q", ["a"]))
    await asyncio.sleep(0.05)
    first.cancel()
    await asyncio.sleep(0.01)
    with pytest.raises(OverloadedError):  # the cancelled call is still running in the worker
        await engine.score("q", ["b"])
    gate.set()
    await asyncio.sleep(0.1)
    assert await engine.score("q", ["b"]) == [1.0]
    await engine.stop()


def test_options_reject_values_that_change_behaviour() -> None:
    for bad in ({"queue_size": 0}, {"forward_batch": 0}, {"max_wait_ms": -1.0},
                {"prefix_kv": True}):  # fmt: skip
        with pytest.raises(ValueError):  # noqa: PT011
            EngineOptions(**bad)


class ShortBackend(LenBackend):
    def score_groups(self, groups: Sequence[Group], opts: EngineOptions) -> list[list[float]]:
        return super().score_groups(groups, opts)[:-1]  # one result short


async def test_misaligned_backend_results_fail_the_batch_not_the_batcher() -> None:
    engine = RerankEngine(ShortBackend(), MICRO)
    await engine.start()
    got = await asyncio.gather(engine.score("q", ["a"]), engine.score("q", ["b"]),
                               return_exceptions=True)  # fmt: skip
    assert all(isinstance(g, DependencyUnavailableError) for g in got)
    with pytest.raises(DependencyUnavailableError):  # the batcher is still alive and answering
        await asyncio.wait_for(engine.score("q", ["c"]), 2)
    await engine.stop()


def test_options_reject_non_integer_counts_and_non_finite_waits() -> None:
    with pytest.raises(TypeError):
        EngineOptions(forward_batch=1.5)  # type: ignore[arg-type]
    for wait in (float("nan"), float("inf")):
        with pytest.raises(ValueError):  # noqa: PT011
            EngineOptions(max_wait_ms=wait)
    EngineOptions(max_wait_ms=0)


async def test_failed_warmup_does_not_unfreeze_a_freeze_it_never_made() -> None:
    engine = RerankEngine(LenBackend(fail=True), EngineOptions(gc_freeze=True))
    with pytest.raises(RuntimeError):
        await engine.start(warmup=[("q", ["a"])])
    before = gc.get_freeze_count()
    gc.freeze()
    try:
        frozen = gc.get_freeze_count()
        await engine.stop()
        # untouched (an unfreeze would drop it to ~0; a few objects may be freed meanwhile)
        assert gc.get_freeze_count() > frozen // 2
    finally:
        gc.unfreeze()
    assert gc.get_freeze_count() <= before


async def test_stop_during_warmup_is_terminal() -> None:
    gate = threading.Event()
    engine = RerankEngine(LenBackend(gate), MICRO)
    starting = asyncio.create_task(engine.start(warmup=[("q", ["a"])]))
    await asyncio.sleep(0.05)  # warm-up is blocked in the worker
    stopping = asyncio.create_task(engine.stop())
    await asyncio.sleep(0.05)
    gate.set()
    await stopping
    with pytest.raises(DependencyUnavailableError):
        await starting
    assert engine._task is None  # noqa: SLF001 - no batcher was started after stop()
    with pytest.raises(DependencyUnavailableError):
        await engine.start()


async def test_second_start_is_rejected() -> None:
    engine = RerankEngine(LenBackend(), MICRO)
    await engine.start()
    with pytest.raises(InvalidInputError):
        await engine.start()
    assert await engine.score("q", ["a"]) == [1.0]  # the first batcher still serves
    await engine.stop()


async def test_requests_cancelled_while_queued_are_not_scored() -> None:
    gate = threading.Event()
    be = LenBackend(gate)
    engine = RerankEngine(be, EngineOptions(micro_batch=True, max_wait_ms=1, max_batch_pairs=1))
    await engine.start()
    busy = asyncio.ensure_future(engine.score("busy", ["a"]))  # holds the worker at the gate
    await asyncio.sleep(0.05)
    abandoned = asyncio.ensure_future(engine.score("gone", ["bb"]))
    kept = asyncio.ensure_future(engine.score("kept", ["ccc"]))
    await asyncio.sleep(0.05)
    abandoned.cancel()
    gate.set()
    assert await busy == [1.0]
    assert await kept == [3.0]
    await engine.stop()
    assert [q for call in be.calls for q, _ in call] == ["busy", "kept"]
