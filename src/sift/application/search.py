"""Search use case: query tower → ANN → optional BM25 + RRF → optional rerank, with timings.

Every stage after the first is optional at request time and degrades instead of failing: a
slow or failing reranker returns the first-stage order, a slow or failing dense stage falls back
to BM25 (design.md §5). Blocking work (encoding, ANN, BM25) runs through an injected ``offload``
so the event loop never blocks. Each stage has a deadline; a timed-out offloaded call ends the
caller's wait, but the worker thread finishes its call (Python threads cannot be cancelled), so
the offload pool's size is what bounds that leftover work. BM25 can get its own
``lexical_offload`` so stalled dense work cannot occupy the workers its fallback needs.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from sift.domain.errors import DependencyUnavailableError, InvalidInputError
from sift.domain.fusion import reciprocal_rank_fusion

if TYPE_CHECKING:
    from collections.abc import Sequence
    from concurrent.futures import Executor

    from sift.application.dataset import Catalogue
    from sift.application.ports import LexicalRetriever, QueryEncoder, VectorIndex

Offload = Callable[..., Awaitable[Any]]
MAX_K = 100


class AsyncReranker(Protocol):
    """The serving engine as seen by the use case."""

    async def score(self, query: str, docs: Sequence[str]) -> list[float]:
        """Scores aligned with ``docs``."""
        ...


class UnavailableReranker:
    """Stands in for a configured reranker that could not load: every call degrades."""

    async def score(self, query: str, docs: Sequence[str]) -> list[float]:  # noqa: ARG002
        """Always unavailable (the arguments match the reranker protocol)."""
        msg = "reranker not loaded"
        raise DependencyUnavailableError(msg)


@dataclass(frozen=True)
class SearchBudgets:
    """Per-stage limits; set from measured baselines (design.md §1)."""

    candidates: int = 200
    rerank_depth: int = 50
    rerank_timeout_s: float = 0.5
    encode_timeout_s: float = 0.5
    ann_timeout_s: float = 0.5
    bm25_timeout_s: float = 0.5


@dataclass(frozen=True)
class Hit:
    """One result."""

    item_id: str
    title: str
    score: float


@dataclass
class SearchResult:
    """Results plus per-stage wall-clock milliseconds and the stages that degraded."""

    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)
    degraded: list[str] = field(default_factory=list)


class SearchService:
    """Composes the retrieval stages; holds no global state."""

    def __init__(
        self,
        *,
        catalogue: Catalogue,
        encoder: QueryEncoder | None,
        index: VectorIndex | None,
        lexical: LexicalRetriever | None,
        reranker: AsyncReranker | None,
        offload: Offload,
        lexical_offload: Offload | None = None,
        budgets: SearchBudgets | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._cat = catalogue
        self._encoder = encoder
        self._index = index
        self._lexical = lexical
        self._reranker = reranker
        self._offload = offload
        self._lexical_offload = lexical_offload or offload
        self._budgets = budgets or SearchBudgets()
        self._clock = clock

    @property
    def ready(self) -> bool:
        """At least one first-stage retriever is available."""
        return (self._encoder is not None and self._index is not None) or self._lexical is not None

    async def _timed[T](self, name: str, timings: dict[str, float], coro: Awaitable[T],
                        timeout_s: float) -> T:  # fmt: skip
        """Time a stage and enforce its deadline (a timeout surfaces as a stage failure)."""
        t0 = self._clock()
        try:
            return await asyncio.wait_for(coro, timeout_s)
        except TimeoutError as exc:
            msg = f"{name} exceeded {timeout_s * 1e3:.0f} ms"
            raise DependencyUnavailableError(msg) from exc
        finally:
            timings[name] = (self._clock() - t0) * 1e3

    async def _dense(self, query: str, n: int, timings: dict[str, float]) -> list[int]:
        if self._encoder is None or self._index is None:
            msg = "dense retrieval not loaded"
            raise DependencyUnavailableError(msg)
        enc = self._encoder
        idx = self._index
        b = self._budgets
        vec = await self._timed("encode", timings, self._offload(enc.encode_queries, [query]),
                                b.encode_timeout_s)  # fmt: skip
        _, ids = await self._timed("ann", timings, self._offload(idx.search, vec, n),
                                   b.ann_timeout_s)  # fmt: skip
        return [int(i) for i in ids[0] if i >= 0]

    async def _bm25(self, query: str, n: int, timings: dict[str, float]) -> list[int]:
        if self._lexical is None:
            msg = "BM25 not loaded"
            raise DependencyUnavailableError(msg)
        lex = self._lexical
        _, ids = await self._timed("bm25", timings, self._lexical_offload(lex.search, [query], n),
                                   self._budgets.bm25_timeout_s)  # fmt: skip
        return [int(i) for i in ids[0] if i >= 0]

    async def search(self, query: str, k: int, *, rerank: bool = True,
                     hybrid: bool = False) -> SearchResult:  # fmt: skip
        """Top-``k`` items for ``query``."""
        if not query.strip():
            msg = "query must not be empty"
            raise InvalidInputError(msg)
        if not 1 <= k <= MAX_K:
            msg = f"k must be in [1, {MAX_K}]"
            raise InvalidInputError(msg)
        t_start = self._clock()
        timings: dict[str, float] = {}
        degraded: list[str] = []
        n = max(self._budgets.candidates, k)
        rows: list[int]
        scores: dict[int, float] = {}
        try:
            dense = await self._dense(query, n, timings)
        except Exception:  # noqa: BLE001 - any dense failure degrades to BM25
            dense = []
            degraded.append("dense")
        if hybrid or "dense" in degraded:
            try:
                lexical = await self._bm25(query, n, timings)
            except Exception as exc:  # any lexical failure: keep the dense hits if there are any
                if "dense" in degraded:
                    msg = "no first-stage retriever available"
                    raise DependencyUnavailableError(msg) from exc
                lexical = []
                degraded.append("bm25")
            t0 = self._clock()
            fused = reciprocal_rank_fusion([[str(i) for i in r] for r in (dense, lexical) if r])
            rows = [int(s.item_id) for s in fused][:n]
            scores = {int(s.item_id): s.score for s in fused}
            timings["fusion"] = (self._clock() - t0) * 1e3
        else:
            rows = dense
            scores = {r: 1.0 / (pos + 1) for pos, r in enumerate(dense)}
        if rerank and self._reranker is not None and rows:
            rows, scores = await self._rerank(query, rows, scores, timings, degraded)
        hits = [Hit(self._cat.ids[r], self._cat.titles[r], scores.get(r, 0.0)) for r in rows[:k]]
        timings["total"] = (self._clock() - t_start) * 1e3
        return SearchResult(hits, timings, degraded)

    async def _rerank(
        self, query: str, rows: list[int], scores: dict[int, float],
        timings: dict[str, float], degraded: list[str],
    ) -> tuple[list[int], dict[int, float]]:  # fmt: skip
        assert self._reranker is not None  # noqa: S101 - checked by the caller
        head = rows[: self._budgets.rerank_depth]
        texts = [self._cat.texts[r] for r in head]
        t0 = self._clock()
        try:
            new = await asyncio.wait_for(
                self._reranker.score(query, texts), self._budgets.rerank_timeout_s
            )
            if len(new) != len(head) or any(math.isnan(s) for s in new):
                msg = "reranker returned malformed scores"
                raise DependencyUnavailableError(msg)  # noqa: TRY301 - handled just below
        except Exception:  # noqa: BLE001 - slow, overloaded or broken reranker: degrade
            degraded.append("rerank")
            return rows, scores
        finally:
            timings["rerank"] = (self._clock() - t0) * 1e3
        order = sorted(range(len(head)), key=lambda j: -new[j])
        reranked = [head[j] for j in order] + rows[len(head) :]
        return reranked, scores | {head[j]: new[j] for j in range(len(head))}


async def to_thread[T](fn: Callable[..., T], *args: object) -> T:
    """Default offload: the default thread pool (encoders and FAISS release the GIL)."""
    return await asyncio.to_thread(fn, *args)


def pool_offload(executor: Executor) -> Offload:
    """An offload bound to one executor, so stages can have separate worker pools."""

    async def run(fn: Callable[..., Any], *args: object) -> Any:  # noqa: ANN401
        return await asyncio.get_running_loop().run_in_executor(executor, fn, *args)

    return run
