import asyncio
import math
from collections.abc import Sequence

import pytest

from sift.application.dataset import Catalogue
from sift.application.search import SearchBudgets, SearchService, to_thread
from sift.domain.errors import DependencyUnavailableError, InvalidInputError
from tests.fakes import BruteForceIndex, HashEncoder, KeywordRetriever

CAT = Catalogue(
    ids=["red-mug", "blue-mug", "red-shoe", "lamp", "big-red-mug"],
    titles=["Red mug", "Blue mug", "Red shoe", "Lamp", "Big red mug"],
    texts=["red coffee mug", "blue coffee mug", "red running shoe", "desk lamp",
           "big red coffee mug large"],
)  # fmt: skip


class Reranker:
    def __init__(self, mode: str = "len") -> None:
        self.mode = mode

    async def score(self, query: str, docs: Sequence[str]) -> list[float]:
        if self.mode == "slow":
            await asyncio.sleep(1)
        if self.mode == "fail":
            msg = "down"
            raise RuntimeError(msg)
        if self.mode == "nan":
            return [math.nan] * len(docs)
        return [float(len(d)) for d in docs]


def service(**kw: object) -> SearchService:
    enc = HashEncoder()
    idx = BruteForceIndex()
    idx.add(enc.encode_items(CAT.texts))
    args: dict[str, object] = {
        "catalogue": CAT, "encoder": enc, "index": idx, "lexical": KeywordRetriever(CAT.texts),
        "reranker": Reranker(), "offload": to_thread,
        "budgets": SearchBudgets(candidates=5, rerank_depth=3, rerank_timeout_s=0.1),
    }  # fmt: skip
    args.update(kw)
    return SearchService(**args)  # type: ignore[arg-type]


async def test_dense_then_rerank() -> None:
    res = await service().search("red mug", 3)
    assert len(res.hits) == 3
    assert res.degraded == []
    assert {"encode", "ann", "rerank", "total"} <= res.timings_ms.keys()
    assert res.hits[0].item_id == "big-red-mug"  # longest text wins the fake reranker


async def test_no_rerank_keeps_dense_order() -> None:
    res = await service().search("red mug", 2, rerank=False)
    assert res.hits[0].item_id == "red-mug"
    assert "rerank" not in res.timings_ms


async def test_hybrid_fuses_bm25() -> None:
    res = await service().search("running shoe", 2, rerank=False, hybrid=True)
    assert res.hits[0].item_id == "red-shoe"
    assert {"bm25", "fusion"} <= res.timings_ms.keys()


@pytest.mark.parametrize("mode", ["slow", "fail", "nan"])
async def test_bad_reranker_degrades(mode: str) -> None:
    res = await service(reranker=Reranker(mode)).search("red mug", 3)
    assert res.degraded == ["rerank"]
    assert res.hits[0].item_id == "red-mug"


async def test_dense_down_falls_back_to_bm25() -> None:
    res = await service(encoder=None).search("running shoe", 2, rerank=False)
    assert res.degraded == ["dense"]
    assert res.hits[0].item_id == "red-shoe"


async def test_hybrid_without_bm25_degrades() -> None:
    res = await service(lexical=None).search("red mug", 2, rerank=False, hybrid=True)
    assert res.degraded == ["bm25"]


async def test_nothing_loaded() -> None:
    svc = service(encoder=None, lexical=None)
    assert not svc.ready
    with pytest.raises(DependencyUnavailableError):
        await svc.search("red mug", 2)


async def test_validation() -> None:
    svc = service()
    assert svc.ready
    with pytest.raises(InvalidInputError):
        await svc.search(" ", 2)
    with pytest.raises(InvalidInputError):
        await svc.search("mug", 0)


async def test_slow_encoder_hits_its_deadline_and_falls_back_to_bm25() -> None:
    async def offload(fn: object, *args: object) -> object:
        if getattr(fn, "__name__", "") == "encode_queries":
            await asyncio.sleep(1)
        return await to_thread(fn, *args)  # type: ignore[arg-type]

    budgets = SearchBudgets(candidates=5, rerank_depth=3, rerank_timeout_s=0.1,
                            encode_timeout_s=0.05)  # fmt: skip
    res = await service(offload=offload, budgets=budgets).search("running shoe", 2, rerank=False)
    assert res.degraded == ["dense"]
    assert res.hits[0].item_id == "red-shoe"
    assert res.timings_ms["encode"] < 500  # the deadline cut the wait, not the 1 s sleep


class BrokenLexical:
    def search(self, queries: Sequence[str], k: int) -> object:
        msg = "bm25 internals"
        raise ValueError(msg)


async def test_any_bm25_error_keeps_the_dense_hits() -> None:
    res = await service(lexical=BrokenLexical()).search("red mug", 2, rerank=False, hybrid=True)
    assert res.degraded == ["bm25"]
    assert res.hits[0].item_id == "red-mug"


async def test_both_first_stages_failing_is_unavailable() -> None:
    with pytest.raises(DependencyUnavailableError):
        await service(encoder=None, lexical=BrokenLexical()).search("red mug", 2)


async def test_bm25_runs_on_its_own_offload() -> None:
    seen: list[str] = []

    async def lexical(fn: object, *args: object) -> object:
        seen.append(getattr(fn, "__name__", ""))
        return await to_thread(fn, *args)  # type: ignore[arg-type]

    res = await service(lexical_offload=lexical).search("shoe", 2, rerank=False, hybrid=True)
    assert seen == ["search"]
    assert "bm25" in res.timings_ms
