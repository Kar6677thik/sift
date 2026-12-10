"""HTTP API: parse input, call the use case, format output (no business logic here)."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import structlog
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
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
    from collections.abc import Awaitable, Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]

    from opentelemetry.trace import Tracer

    from sift.application.search import AsyncReranker, SearchService

log = structlog.get_logger()
LATENCY_BUCKETS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
MAX_RERANK_DOCS = 256
MAX_DOC_CHARS = 4096
MAX_BODY_BYTES = 2 * 1024 * 1024  # 256 documents of 4,096 characters, with JSON overhead
RETRY_AFTER_S = "1"
UNMATCHED = "unmatched"  # one label for every path no route serves (bounded label set)
UI_DIR = Path(__file__).parent / "ui"  # the search console: static files, no build step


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


class StackInfo(BaseModel):
    """What this process serves, so a client can describe it without hardcoding the stack."""

    items: int
    encoder: str | None
    index: str | None
    bm25: bool
    reranker: str | None
    rerank_depth: int
    candidates: int
    deadlines_ms: dict[str, int]
    demo: bool


class RerankIn(BaseModel):
    """``POST /rerank`` body."""

    query: str = Field(min_length=1, max_length=512)
    documents: list[Annotated[str, Field(max_length=MAX_DOC_CHARS)]] = Field(
        max_length=MAX_RERANK_DOCS
    )


class RerankOut(BaseModel):
    """``POST /rerank`` response."""

    scores: list[float]


def _route(request: Request) -> str:
    """The matched route template, never the raw path (callers choose paths)."""
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else UNMATCHED


def create_app(
    service: SearchService, reranker: AsyncReranker | None, *,
    lifespan: Lifespan | None = None, tracer: Tracer | None = None,
    instance_id: str | None = None,
) -> FastAPI:  # fmt: skip
    """The ASGI app around an already-built service (see ``bootstrap``)."""
    app = FastAPI(title="Sift", version="1", lifespan=lifespan)
    m = Metrics()  # per app: tests and replicas never share a registry
    spans = tracer or trace.get_tracer("sift")  # the no-op API tracer unless one is injected

    @app.exception_handler(RequestValidationError)
    async def invalid_input(_: Request, exc: RequestValidationError) -> JSONResponse:
        # design.md §4: malformed input is a 400 everywhere, not FastAPI's default 422
        return JSONResponse({"detail": jsonable(exc.errors())}, status_code=400)

    @app.middleware("http")
    async def observe(request: Request,
                      call_next: Callable[[Request], Awaitable[Response]]) -> Response:  # fmt: skip
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        t0 = time.perf_counter()
        with spans.start_as_current_span(f"HTTP {request.method}") as span:
            ctx = span.get_span_context()
            structlog.contextvars.bind_contextvars(
                request_id=rid, trace_id=f"{ctx.trace_id:032x}" if ctx.is_valid else None
            )
            try:
                response = await _bounded(request, call_next)
            except Exception:  # last resort: still counted, logged and tagged with the ID
                log.exception("request.failed", path=request.url.path)
                response = JSONResponse({"detail": "internal error"}, status_code=500)
            finally:
                structlog.contextvars.unbind_contextvars("request_id", "trace_id")
            endpoint = _route(request)
            span.update_name(f"{request.method} {endpoint}")
            span.set_attribute("http.status_code", response.status_code)
        m.latency.labels(endpoint).observe(time.perf_counter() - t0)
        m.requests.labels(endpoint, str(response.status_code)).inc()
        response.headers["x-request-id"] = rid
        return response

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"} | ({"instance": instance_id} if instance_id else {})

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
        except (OverloadedError, DependencyUnavailableError) as exc:
            raise HTTPException(503, str(exc), headers={"Retry-After": RETRY_AFTER_S}) from exc
        return RerankOut(scores=scores)

    return app


def add_console(app: FastAPI, info: StackInfo) -> None:
    """The search console at ``/`` and ``GET /info``, which it reads to describe the stack."""

    @app.get("/info")
    async def info_endpoint() -> StackInfo:
        return info

    @app.get("/", include_in_schema=False)
    async def console() -> FileResponse:
        return FileResponse(UI_DIR / "index.html")

    app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")


async def _bounded(request: Request,
                   call_next: Callable[[Request], Awaitable[Response]]) -> Response:  # fmt: skip
    """Reject oversized bodies by Content-Length before anything parses them."""
    length = request.headers.get("content-length")
    if length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
        return JSONResponse({"detail": "request body too large"}, status_code=413)
    if length is None and request.method in {"POST", "PUT", "PATCH"}:
        return JSONResponse({"detail": "Content-Length required"}, status_code=411)
    return await call_next(request)


def jsonable(errors: Sequence[Any]) -> list[Any]:
    """Validation errors without the raw input objects (they may not be JSON-serialisable)."""
    return [{k: v for k, v in dict(e).items() if k in {"loc", "msg", "type"}} for e in errors]
