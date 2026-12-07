import httpx
import pytest

from sift.application.search import SearchService
from sift.domain.errors import OverloadedError
from sift.entrypoints.api import create_app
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
        assert (await c.get("/search", params={"q": "mug", "k": 0})).status_code == 422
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
        assert (await c.get("/search", params={"q": q})).status_code == 422
    assert CAT.ids
