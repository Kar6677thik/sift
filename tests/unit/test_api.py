import httpx
import pytest

from sift.application.search import SearchService
from sift.domain.errors import OverloadedError
from sift.entrypoints.api import StackInfo, add_console, create_app
from tests.unit.test_search import CAT, Reranker, service


class Overloaded:
    async def score(self, query: str, docs: object) -> list[float]:
        msg = "full"
        raise OverloadedError(msg)


def client(svc: SearchService, reranker: object = None) -> httpx.AsyncClient:
    app = create_app(svc, reranker)  # type: ignore[arg-type]
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_search_endpoint_and_metrics() -> None:
    async with client(service(), Reranker()) as c:
        r = await c.get("/search", params={"q": "red mug", "k": 2}, headers={"x-request-id": "abc"})
        assert r.status_code == 200
        body = r.json()
        assert len(body["results"]) == 2
        assert "total" in body["timings_ms"]
        assert r.headers["x-request-id"] == "abc"
        assert (await c.get("/healthz")).json() == {"status": "ok"}
        assert (await c.get("/readyz")).status_code == 200
        text = (await c.get("/metrics")).text
        assert 'sift_requests_total{endpoint="/search",status="200"} 1.0' in text
        assert 'sift_stage_seconds_count{stage="ann"} 1.0' in text


async def test_errors_map_to_status_codes() -> None:
    async with client(service(encoder=None, lexical=None)) as c:
        assert (await c.get("/readyz")).status_code == 503
        r = await c.get("/search", params={"q": "mug"})
        assert r.status_code == 503
        assert r.headers["retry-after"] == "1"
        assert (await c.get("/search", params={"q": "mug", "k": 0})).status_code == 400
        assert (await c.post("/rerank", json={"query": "q", "documents": ["a"]})).status_code == 503


async def test_rerank_endpoint() -> None:
    async with client(service(), Reranker()) as c:
        r = await c.post("/rerank", json={"query": "q", "documents": ["a", "bbb"]})
        assert r.json() == {"scores": [1.0, 3.0]}
    async with client(service(), Overloaded()) as c:
        r = await c.post("/rerank", json={"query": "q", "documents": ["a"]})
        assert r.status_code == 503


@pytest.mark.parametrize("q", ["", "x" * 600])
async def test_query_validation(q: str) -> None:
    async with client(service()) as c:
        assert (await c.get("/search", params={"q": q})).status_code == 400
    assert CAT.ids


class Broken:
    async def score(self, query: str, docs: object) -> list[float]:
        msg = "kaboom"
        raise RuntimeError(msg)


async def test_unknown_paths_share_one_metric_label() -> None:
    async with client(service()) as c:
        for i in range(3):
            assert (await c.get(f"/missing/{i}")).status_code == 404
        text = (await c.get("/metrics")).text
    assert 'sift_requests_total{endpoint="unmatched",status="404"} 3.0' in text
    assert "/missing/" not in text


async def test_unexpected_errors_are_counted_and_tagged() -> None:
    async with client(service(), Broken()) as c:
        r = await c.post("/rerank", json={"query": "q", "documents": ["a"]},
                         headers={"x-request-id": "rid"})  # fmt: skip
        assert r.status_code == 500
        assert r.headers["x-request-id"] == "rid"
        text = (await c.get("/metrics")).text
    assert 'sift_requests_total{endpoint="/rerank",status="500"} 1.0' in text


async def test_oversized_rerank_input_is_rejected() -> None:
    async with client(service(), Reranker()) as c:
        long_doc = {"query": "q", "documents": ["x" * 5000]}
        assert (await c.post("/rerank", json=long_doc)).status_code == 400
        big = await c.post("/rerank", content=b"{}", headers={"content-length": str(3 << 20)})
        assert big.status_code == 413


async def test_healthz_echoes_the_instance_id() -> None:
    app = create_app(service(), None, instance_id="run-1")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.get("/healthz")).json() == {"status": "ok", "instance": "run-1"}


async def test_info_and_console_are_served() -> None:
    info = StackInfo(items=3, encoder="enc", index="flat", bm25=True, reranker=None,
                     rerank_depth=50, candidates=200, deadlines_ms={"rerank": 500},
                     demo=True)  # fmt: skip
    app = create_app(service(), None)
    add_console(app, info)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.get("/info")).json()["items"] == 3
        page = await c.get("/")
        assert page.status_code == 200
        assert "<h1>Search</h1>" in page.text
        assert (await c.get("/ui/console.js")).status_code == 200


async def test_the_api_alone_serves_no_console() -> None:
    async with client(service()) as c:
        assert (await c.get("/info")).status_code == 404
