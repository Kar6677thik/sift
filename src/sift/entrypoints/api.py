"""HTTP API: parse input, call the use case, format output (no business logic here)."""

from __future__ import annotations

import time
import uuid
from typing import TYPE_CHECKING, Annotated

import structlog
from fastapi import FastAPI, HTTPException, Query, Request, Response
from opentelemetry import trace
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    GCCollector,
    Histogram,
    PlatformCollector,
    ProcessCollector,
    generate_latest,
)
from pydantic import BaseModel, Field

from sift.domain.errors import DependencyUnavailableError, InvalidInputError, OverloadedError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from contextlib import AbstractAsyncContextManager

    Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]

    from sift.application.search import AsyncReranker, SearchService

log = structlog.get_logger()
tracer = trace.get_tracer("sift")
LATENCY_BUCKETS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
MAX_RERANK_DOCS = 256
RETRY_AFTER_S = "1"


class Metrics:
    """RED metrics per endpoint plus per-stage latency (own registry: no globals)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)  # USE: CPU seconds, RSS, open fds
        GCCollector(registry=self.registry)
        PlatformCollector(registry=self.registry)
        self.requests = Counter("sift_requests_total", "Requests", ["endpoint", "status"],
                                registry=self.registry)  # fmt: skip
        self.latency = Histogram("sift_request_seconds", "Request latency", ["endpoint"],
                                 buckets=LATENCY_BUCKETS, registry=self.registry)  # fmt: skip
        self.stage = Histogram("sift_stage_seconds", "Per-stage latency", ["stage"],
                               buckets=LATENCY_BUCKETS, registry=self.registry)  # fmt: skip
        self.degraded = Counter("sift_degraded_total", "Degraded responses", ["stage"],
                                registry=self.registry)  # fmt: skip


class HitOut(BaseModel):
    """One search result."""

    item_id: str
    title: str
    score: float


class SearchOut(BaseModel):
    """``GET /search`` response."""

    query: str
    results: list[HitOut]
    timings_ms: dict[str, float]
    degraded: list[str]


class RerankIn(BaseModel):
    """``POST /rerank`` body."""

    query: str = Field(min_length=1, max_length=512)
    documents: list[str] = Field(max_length=MAX_RERANK_DOCS)


class RerankOut(BaseModel):
    """``POST /rerank`` response."""

    scores: list[float]


def create_app(
    service: SearchService, reranker: AsyncReranker | None, metrics: Metrics | None = None,
    lifespan: Lifespan | None = None,
) -> FastAPI:  # fmt: skip
    """The ASGI app around an already-built service (see ``bootstrap``)."""
    app = FastAPI(title="Sift", version="1", lifespan=lifespan)
    m = metrics or Metrics()

    @app.middleware("http")
    async def observe(request: Request,
                      call_next: Callable[[Request], Awaitable[Response]]) -> Response:  # fmt: skip
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        structlog.contextvars.bind_contextvars(request_id=rid)
        t0 = time.perf_counter()
        endpoint = request.url.path
        try:
            with tracer.start_as_current_span(f"{request.method} {endpoint}"):
                response = await call_next(request)
        finally:
            structlog.contextvars.unbind_contextvars("request_id")
        m.latency.labels(endpoint).observe(time.perf_counter() - t0)
        m.requests.labels(endpoint, str(response.status_code)).inc()
        response.headers["x-request-id"] = rid
        return response

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, str]:
        if not service.ready:
            raise HTTPException(503, "not ready")
        return {"status": "ready"}

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(generate_latest(m.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/search")
    async def search(
        q: Annotated[str, Query(min_length=1, max_length=512)],
        k: Annotated[int, Query(ge=1, le=100)] = 10,
        rerank: bool = True,  # noqa: FBT001, FBT002 - query flags
        hybrid: bool = False,  # noqa: FBT001, FBT002
    ) -> SearchOut:
        try:
            res = await service.search(q, k, rerank=rerank, hybrid=hybrid)
        except InvalidInputError as exc:
            raise HTTPException(400, str(exc)) from exc
        except DependencyUnavailableError as exc:
            raise HTTPException(503, str(exc), headers={"Retry-After": RETRY_AFTER_S}) from exc
        for stage, ms in res.timings_ms.items():
            m.stage.labels(stage).observe(ms / 1e3)
        for stage in res.degraded:
            m.degraded.labels(stage).inc()
        return SearchOut(
            query=q,
            results=[HitOut(item_id=h.item_id, title=h.title, score=h.score) for h in res.hits],
            timings_ms=res.timings_ms,
            degraded=res.degraded,
        )

    @app.post("/rerank")
    async def rerank_endpoint(body: RerankIn) -> RerankOut:
        if reranker is None:
            raise HTTPException(503, "reranker not loaded")
        try:
            scores = await reranker.score(body.query, body.documents)
        except InvalidInputError as exc:
            raise HTTPException(400, str(exc)) from exc
        except OverloadedError as exc:
            raise HTTPException(503, str(exc), headers={"Retry-After": RETRY_AFTER_S}) from exc
        return RerankOut(scores=scores)

    return app
