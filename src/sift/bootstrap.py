"""Composition root: the only module that constructs concrete adapters (ADR-0001)."""

from __future__ import annotations

import os
import shutil
from typing import TYPE_CHECKING, Any

import structlog

from sift.adapters.artifact_store import FileArtifactStore
from sift.adapters.bm25 import Bm25Retriever
from sift.adapters.cross_encoder import CrossEncoderScorer
from sift.adapters.esci import PreparedDataset
from sift.adapters.faiss_index import FaissIndex, IndexSpec
from sift.adapters.st_encoder import BGE_QUERY_PREFIX, SentenceTransformerEncoder
from sift.application.dataset import Catalogue
from sift.domain.errors import ArtifactError
from sift.serving.backends import CrossEncoderBackend, ScoringBackend, YesNoLlmBackend
from sift.serving.options import EngineOptions

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from fastapi import FastAPI

    from sift.adapters.llm_summariser import LlmSummariser
    from sift.config import Settings

log = structlog.get_logger()
QUERY_PREFIXES = {"bge": BGE_QUERY_PREFIX, "": ""}
# The full M3 cross-encoder stack (every applicable optimisation on); one place to change it.
# It is the configuration under test in M6, not a claim that it measured best.
SERVING_OPTIONS = EngineOptions(
    forward_batch=64,
    batch_tokenize=True,
    micro_batch=True,
    max_batch_pairs=256,
    max_wait_ms=5,
    length_buckets=True,
    gc_freeze=True,
)


def _device() -> str:
    """``cuda`` when a GPU is visible, else ``cpu``."""
    import torch  # noqa: PLC0415 - keep torch off the import path of light commands

    return "cuda" if torch.cuda.is_available() else "cpu"


def device() -> str:
    """``cuda`` when a GPU is visible, else ``cpu``."""
    return _device()


def artifact_store(root: Path) -> FileArtifactStore:
    """The artifact store rooted at ``root``."""
    return FileArtifactStore(root)


def dataset(store: FileArtifactStore, digest: str) -> PreparedDataset:
    """A prepared dataset artifact (hash-verified)."""
    store.verify("dataset", digest)
    return PreparedDataset(store.path("dataset", digest))


def query_prefix(name: str) -> str:
    """Resolve a named instruction prefix (``bge``) or pass a literal one through."""
    return QUERY_PREFIXES.get(name, name)


def encoder(
    model: str, *, query_prefix: str, batch_size: int, fp16: bool = False
) -> SentenceTransformerEncoder:
    """A sentence-transformers two-tower encoder on the best available device."""
    dev = device()
    return SentenceTransformerEncoder.load(
        model,
        device=dev,
        query_prefix=QUERY_PREFIXES.get(query_prefix, query_prefix),
        batch_size=batch_size,
        fp16=fp16 and dev == "cuda",
    )


def bm25(documents: list[str]) -> Bm25Retriever:
    """A freshly built BM25 index."""
    return Bm25Retriever.build(documents)


def vector_index(spec: IndexSpec, dim: int) -> FaissIndex:
    """An empty FAISS index."""
    return FaissIndex.create(spec, dim)


def cross_encoder(
    model: str, *, batch_size: int, max_length: int, fp16: bool = False
) -> CrossEncoderScorer:
    """An offline cross-encoder scorer (FP16 only on a GPU)."""
    dev = device()
    return CrossEncoderScorer(
        model, device=dev, batch_size=batch_size, max_length=max_length, fp16=fp16 and dev == "cuda"
    )


def serving_backend(
    kind: str, model: str, *, dtype: str = "fp32", max_length: int = 256, device: str = "auto"
) -> ScoringBackend:
    """A reranker backend for the serving engine (``cross-encoder`` or ``yes-no-llm``)."""
    import torch  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    dev = "cpu" if device == "cpu" else _device()
    torch_dtype = torch.float16 if dtype == "fp16" and dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model)
    if kind == "cross-encoder":
        net = AutoModelForSequenceClassification.from_pretrained(model, dtype=torch_dtype)
        return CrossEncoderBackend(net, tok, device=dev, max_length=max_length, name=model)
    if kind == "onnx-cross-encoder":
        return _onnx_backend(model, tok, dtype=dtype, max_length=max_length)
    if kind == "yes-no-llm":
        tok.padding_side = "left"
        net = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype)
        return YesNoLlmBackend(net, tok, device=dev, max_doc_tokens=max_length, name=model)
    msg = f"unknown backend kind {kind!r}"
    raise ValueError(msg)


def _onnx_backend(model: str, tok: Any, *, dtype: str, max_length: int) -> ScoringBackend:  # noqa: ANN401
    """Export (once) and load an ONNX Runtime cross-encoder; ``int8`` adds dynamic quantisation."""
    from transformers import AutoModelForSequenceClassification  # noqa: PLC0415

    from sift.adapters.artifact_store import file_sha256  # noqa: PLC0415
    from sift.config import Settings  # noqa: PLC0415
    from sift.serving.onnx_backend import (  # noqa: PLC0415
        OnnxCrossEncoderBackend,
        export,
        onnx_cache_key,
        publish_atomically,
        quantize_int8,
    )

    cache = Settings().artifacts_dir / "onnx"
    cache.mkdir(parents=True, exist_ok=True)
    net = AutoModelForSequenceClassification.from_pretrained(model)
    fp32 = cache / f"{onnx_cache_key(model, net.config.to_json_string())}.onnx"
    if not fp32.is_file():
        publish_atomically(fp32, lambda tmp: export(net, tok, tmp))
    path = fp32
    if dtype == "int8":  # keyed by the fp32 bytes, so a re-export never pairs with a stale int8
        path = cache / f"{fp32.stem}.{file_sha256(fp32)[:16]}.int8.onnx"
        if not path.is_file():
            # Quantise a private snapshot and name the result by the snapshot's own digest, so a
            # concurrent fp32 re-publish cannot pair one graph's int8 with another's digest.
            snap = cache / f".{fp32.stem}.{os.getpid()}.snapshot.onnx"
            try:
                shutil.copyfile(fp32, snap)
                path = cache / f"{fp32.stem}.{file_sha256(snap)[:16]}.int8.onnx"
                if not path.is_file():
                    publish_atomically(path, lambda tmp: quantize_int8(snap, tmp))
            finally:
                snap.unlink(missing_ok=True)
    return OnnxCrossEncoderBackend(path, tok, max_length=max_length, name=f"{model}-onnx-{dtype}")


def summariser(model: str) -> LlmSummariser:
    """The offline LLM summariser (FP16 on a GPU)."""
    from sift.adapters.llm_summariser import LlmSummariser  # noqa: PLC0415

    dev = _device()
    return LlmSummariser(model, device=dev, fp16=dev == "cuda")


def summariser_settings(model: str) -> dict[str, Any]:
    """Everything that shapes a summary, without loading the model (the summary cache key)."""
    from sift.adapters.llm_summariser import generation_settings  # noqa: PLC0415

    return generation_settings(model, fp16=_device() == "cuda")


# --------------------------------------------------------------------------- serving


def index_artifact(store: FileArtifactStore, dataset_digest: str, *, model: str,
                   query_prefix: str, spec: IndexSpec) -> tuple[str, Any]:  # fmt: skip
    """Run the offline item tower and store the index; returns (digest, build report)."""
    import json  # noqa: PLC0415

    from sift.application.build_index import build_index  # noqa: PLC0415

    cat = dataset(store, dataset_digest).catalogue()
    enc = encoder(model, query_prefix=query_prefix, batch_size=256, fp16=True)
    index = vector_index(spec, enc.dim)
    report = build_index(cat.texts, enc, index)
    meta = {"dataset": dataset_digest, "model": model, "query_prefix": query_prefix,
            "spec": _spec_dict(spec)}  # fmt: skip
    with store.create("index", meta | {"report": report.__dict__}) as art:
        index.save(art.dir / "index.faiss")
        (art.dir / "meta.json").write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
    return art.digest, report


def _spec_dict(spec: IndexSpec) -> dict[str, Any]:
    import dataclasses  # noqa: PLC0415

    return dataclasses.asdict(spec)


def _demo_catalogue(path: Path) -> Catalogue:
    import csv  # noqa: PLC0415

    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return Catalogue(
        ids=[r["item_id"] for r in rows],
        titles=[r["title"] for r in rows],
        texts=[f"{r['title']} | {r['brand']} | {r['color']}" for r in rows],
    )


def search_app(settings: Settings) -> FastAPI:
    """Build every adapter from settings and return the ASGI app (the service's root)."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    from contextlib import asynccontextmanager  # noqa: PLC0415

    from sift.application.search import (  # noqa: PLC0415
        SearchBudgets,
        SearchService,
        pool_offload,
    )
    from sift.entrypoints.api import StackInfo, add_console, create_app  # noqa: PLC0415
    from sift.serving.engine import RerankEngine  # noqa: PLC0415

    store = artifact_store(settings.artifacts_dir)
    engine: RerankEngine | None = None
    cat, enc, idx, stack = _first_stage(settings, store)
    if settings.reranker_model and not settings.demo:
        engine = _reranker_engine(settings, RerankEngine)
    lexical = bm25(list(cat.texts)) if settings.bm25 else None
    dense_pool = ThreadPoolExecutor(settings.offload_threads, thread_name_prefix="dense")
    lexical_pool = ThreadPoolExecutor(settings.offload_threads, thread_name_prefix="bm25")
    service = SearchService(
        catalogue=cat, encoder=enc, index=idx, lexical=lexical,
        reranker=engine if engine is not None else _missing_reranker(settings),
        # separate pools: dense work that outlives its deadline cannot starve the BM25 fallback
        offload=pool_offload(dense_pool), lexical_offload=pool_offload(lexical_pool),
        budgets=SearchBudgets(
            candidates=settings.candidates, rerank_depth=settings.rerank_depth,
            rerank_timeout_s=settings.rerank_timeout_ms / 1e3,
            encode_timeout_s=settings.encode_timeout_ms / 1e3,
            ann_timeout_s=settings.ann_timeout_ms / 1e3,
            bm25_timeout_s=settings.bm25_timeout_ms / 1e3,
        ),
    )  # fmt: skip
    provider = tracer_provider(settings)
    info = StackInfo(
        items=len(cat.ids), encoder=stack["encoder"], index=stack["index"],
        bm25=lexical is not None, reranker=settings.reranker_model if engine else None,
        rerank_depth=settings.rerank_depth, candidates=settings.candidates,
        demo=settings.demo,
        deadlines_ms={"encode": settings.encode_timeout_ms, "ann": settings.ann_timeout_ms,
                      "bm25": settings.bm25_timeout_ms, "rerank": settings.rerank_timeout_ms},
    )  # fmt: skip

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if engine is not None:
            warm = [("warm up query", list(cat.texts[: settings.rerank_depth]))]
            try:
                await engine.start(warmup=warm)
            except Exception:
                log.exception("reranker.warmup_failed")
                await engine.stop()  # terminal: later scores raise and degrade to "rerank"
                info.reranker = None  # stop advertising a reranker that can no longer score
        try:
            yield
        finally:
            if engine is not None:
                await engine.stop()
            dense_pool.shutdown(wait=False, cancel_futures=True)
            lexical_pool.shutdown(wait=False, cancel_futures=True)
            provider.shutdown()

    app = create_app(service, engine, lifespan=lifespan, tracer=provider.get_tracer("sift"),
                     instance_id=settings.instance_id)  # fmt: skip
    add_console(app, info)
    return app


def _first_stage(
    settings: Settings, store: FileArtifactStore
) -> tuple[Catalogue, Any, Any, dict[str, str | None]]:
    """Catalogue, query encoder, ANN index (both ``None`` for a BM25-only service), and labels."""
    import json  # noqa: PLC0415

    from sift.adapters.hashing_encoder import HashingEncoder  # noqa: PLC0415

    enc: Any = None
    idx: Any = None
    stack: dict[str, str | None] = {"encoder": None, "index": None}
    if settings.demo:
        stack = {"encoder": "hashing (demo)", "index": "flat"}
        cat = _demo_catalogue(settings.demo_catalogue)
        enc = HashingEncoder()
        idx = vector_index(IndexSpec("flat"), enc.dim)
        idx.add(enc.encode_items(cat.texts))
    else:
        if settings.dataset is None:
            msg = "set SIFT_DATASET (or SIFT_DEMO=true)"
            raise ArtifactError(msg)
        if settings.index is None and not settings.bm25:
            msg = "no first-stage retriever: set SIFT_INDEX or SIFT_BM25=true"
            raise ArtifactError(msg)
        cat = dataset(store, settings.dataset).catalogue()
        if settings.index is None:  # BM25-only service (design.md §5: ANN index not loaded)
            log.warning("search.no_index", detail="serving BM25 only")
        else:
            store.verify("index", settings.index)  # a hash mismatch still refuses to start
            meta = json.loads(
                (store.path("index", settings.index) / "meta.json").read_text("utf-8")
            )
            if meta.get("dataset") != settings.dataset:  # ANN rows index this catalogue
                msg = (f"index {settings.index} was built for dataset {meta.get('dataset')}, "
                       f"not {settings.dataset}")  # fmt: skip
                raise ArtifactError(msg)
            spec = IndexSpec(**meta["spec"])
            idx = FaissIndex.load(store.path("index", settings.index) / "index.faiss", spec)
            idx.set_search_param(settings.index_search_param)
            enc = encoder(meta["model"], query_prefix=meta["query_prefix"], batch_size=32,
                          fp16=True)  # fmt: skip
            stack = {"encoder": meta["model"], "index": _index_label(spec)}
    return cat, enc, idx, stack


def _index_label(spec: IndexSpec) -> str:
    """A short human name for an index spec (shown by the search console)."""
    if spec.kind == "hnsw":
        return f"HNSW M={spec.hnsw_m}"
    if spec.kind == "ivfpq":
        return f"IVF-PQ {spec.nlist} lists"
    return spec.kind


def _reranker_engine(settings: Settings, engine_cls: Any) -> Any:  # noqa: ANN401
    """The rerank engine, or ``None`` when its model cannot load (the service degrades)."""
    assert settings.reranker_model is not None  # noqa: S101 - checked by the caller
    try:
        backend = serving_backend(settings.reranker_kind, settings.reranker_model,
                                  dtype=settings.reranker_dtype)  # fmt: skip
    except Exception:
        log.exception("reranker.load_failed", model=settings.reranker_model)
        return None
    return engine_cls(backend, SERVING_OPTIONS)


def _missing_reranker(settings: Settings) -> Any:  # noqa: ANN401
    """A configured reranker that failed to load reports ``rerank`` as degraded on every call."""
    from sift.application.search import UnavailableReranker  # noqa: PLC0415

    return UnavailableReranker() if settings.reranker_model and not settings.demo else None


def tracer_provider(settings: Settings) -> Any:  # noqa: ANN401
    """An SDK tracer provider for the API (not installed globally; shut down with the app)."""
    from opentelemetry.sdk.resources import Resource  # noqa: PLC0415
    from opentelemetry.sdk.trace import TracerProvider  # noqa: PLC0415
    from opentelemetry.sdk.trace.export import (  # noqa: PLC0415
        BatchSpanProcessor,
        ConsoleSpanExporter,
    )

    provider = TracerProvider(resource=Resource.create({"service.name": "sift"}))
    if settings.trace_console:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    return provider
