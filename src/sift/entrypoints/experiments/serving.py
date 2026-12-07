"""Reranker serving ablation (M3/M4).

Workload: ESCI Task-1 rerank requests (a query and its judged products) from the dev split, so
every request also yields a graded NDCG@10 and quality can be checked for each optimisation.

Phase 1, per config: warm up, then ``repetitions`` closed-loop passes over the workload
(throughput, items/s); the first pass's scores give NDCG@10 per query.
Phase 2, per config and latency point: open-loop Poisson load for a fixed duration, ``repetitions``
times, recording request latency and every GC pause.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import structlog

from sift import bootstrap
from sift.domain.metrics import ndcg_at_k
from sift.domain.stats import compare
from sift.entrypoints.experiments.results import new_result_dir, write_json
from sift.serving.engine import RerankEngine
from sift.serving.gc_monitor import GcMonitor
from sift.serving.loadgen import closed_loop, open_loop
from sift.serving.options import EngineOptions

if TYPE_CHECKING:
    from pathlib import Path

    from sift.application.dataset import QuerySet
    from sift.entrypoints.experiments.config import BackendConfig, ServingExperiment
    from sift.serving.backends import Group, ScoringBackend

log = structlog.get_logger()
PCT = (50, 95, 99)


def _workload(exp: ServingExperiment, qs: QuerySet, texts: dict[str, str]) -> tuple[
    list[Group], list[list[str]]]:  # fmt: skip
    groups: list[Group] = []
    item_ids: list[list[str]] = []
    for qid, qtext in zip(qs.ids, qs.texts, strict=True):
        items = qs.judged(qid)[: exp.max_docs]
        if items:
            groups.append((qtext, [texts[i] for i in items]))
            item_ids.append(items)
    return groups, item_ids


def _ndcg(scores: dict[int, list[float]], item_ids: list[list[str]], qs: QuerySet,
          qids: list[str]) -> list[float]:  # fmt: skip
    out = []
    for i, items in enumerate(item_ids):
        ranking = [items[j] for j in np.argsort(-np.asarray(scores[i]), kind="stable")]
        out.append(ndcg_at_k(ranking, qs.gains(qids[i]), 10))
    return out


def _effective_dtype(b: BackendConfig) -> str:
    """What actually ran: FP16 falls back to FP32 off the GPU (``bootstrap.serving_backend``)."""
    if b.kind == "onnx-cross-encoder":
        return b.dtype  # fp32 or int8, validated in BackendConfig
    on_gpu = b.device != "cpu" and bootstrap.device() == "cuda"
    return "fp16" if b.dtype == "fp16" and on_gpu else "fp32"


def _backend_key(b: BackendConfig) -> str:
    return b.model_dump_json()


def _pct(values: list[float]) -> list[float]:
    if not values:
        return [float("nan")] * len(PCT)
    return [float(x) for x in np.percentile(values, PCT)]


async def _throughput(
    engine_backend: ScoringBackend, opts: EngineOptions, groups: list[Group],
    exp: ServingExperiment,
) -> tuple[list[dict[str, Any]], dict[int, list[float]]]:  # fmt: skip
    rows = []
    scores: dict[int, list[float]] = {}
    engine = RerankEngine(engine_backend, opts)
    try:  # start() inside: a cancelled warm-up still stops the worker and joins the executor
        await engine.start(warmup=groups[: exp.warmup_requests])
        for rep in range(exp.repetitions):
            with GcMonitor() as gcm:
                res = await closed_loop(engine, groups, exp.concurrency)
            if rep == 0:
                scores = res.scores
            p = _pct(res.latencies_ms)
            rows.append({
                "rep": rep, "items_per_s": res.items_per_s,
                "requests_per_s": len(groups) / res.wall_s, "items": res.items,
                "wall_s": res.wall_s, "lat_p50_ms": p[0], "lat_p95_ms": p[1], "lat_p99_ms": p[2],
                "gc_count": len(gcm.pauses_ms), "gc_max_ms": max(gcm.pauses_ms, default=0.0),
                "mean_batch_pairs": float(np.mean(engine.stats.batch_sizes)),
            })  # fmt: skip
            engine.stats.batch_sizes.clear()
    finally:
        await engine.stop()
    return rows, scores


async def _latency(backend: ScoringBackend, opts: EngineOptions, groups: list[Group],
                   exp: ServingExperiment, rps: float) -> list[dict[str, Any]]:  # fmt: skip
    rows = []
    engine = RerankEngine(backend, opts)
    try:  # start() inside: a cancelled warm-up still stops the worker and joins the executor
        await engine.start(warmup=groups[: exp.warmup_requests])
        for rep in range(exp.repetitions):
            with GcMonitor() as gcm:
                res = await open_loop(engine, groups, rps=rps, duration_s=exp.latency_duration_s,
                                      seed=exp.seed + rep)  # fmt: skip
            p = _pct(res.latencies_ms)
            g = _pct(gcm.pauses_ms)
            rows.append({
                "rep": rep, "rps": rps, "completed": len(res.latencies_ms),
                "rejected": res.rejected, "items_per_s": res.items_per_s,
                "lat_p50_ms": p[0], "lat_p95_ms": p[1], "lat_p99_ms": p[2],
                "gc_count": len(gcm.pauses_ms), "gc_p99_ms": g[2],
                "gc_max_ms": max(gcm.pauses_ms, default=0.0),
                "gc_gen2": sum(1 for x in gcm.generations if x == 2),  # noqa: PLR2004
            })  # fmt: skip
    finally:
        await engine.stop()
    return rows


def run_serving(exp: ServingExperiment, *, dataset_digest: str, store_root: Path,
                results_root: Path, raw_config: dict[str, Any]) -> Path:  # fmt: skip
    """Execute the ablation and write raw results."""
    out = new_result_dir(results_root, exp.name, raw_config | {"dataset_digest": dataset_digest})
    store = bootstrap.artifact_store(store_root)
    ds = bootstrap.dataset(store, dataset_digest)
    qs = ds.queries(exp.split, limit=exp.queries)
    cat = ds.catalogue()
    texts = dict(zip(cat.ids, cat.texts, strict=True))
    del cat
    groups, item_ids = _workload(exp, qs, texts)
    qids = [q for q in qs.ids if qs.judged(q)]
    log.info("serving.workload", requests=len(groups), items=sum(len(d) for _, d in groups))

    backends: dict[str, ScoringBackend] = {}

    def backend_for(cfg_backend: BackendConfig | None) -> ScoringBackend:
        b = cfg_backend or exp.backend
        key = _backend_key(b)
        if key not in backends:
            backends[key] = bootstrap.serving_backend(
                b.kind, b.model, dtype=b.dtype, max_length=b.max_length, device=b.device
            )
        return backends[key]

    thr_rows: list[dict[str, Any]] = []
    quality: dict[str, list[float]] = {}
    for cfg in exp.configs:
        opts = replace(EngineOptions(), **cfg.options)  # type: ignore[arg-type]
        log.info("serving.throughput", config=cfg.name, options=opts.label())
        rows, scores = asyncio.run(_throughput(backend_for(cfg.backend), opts, groups, exp))
        quality[cfg.name] = _ndcg(scores, item_ids, qs, qids)
        b = cfg.backend or exp.backend
        thr_rows.extend({"config": cfg.name, "options": opts.label(), "model": b.model,
                         "dtype": _effective_dtype(b), **r} for r in rows)  # fmt: skip

    thr = pd.DataFrame(thr_rows)
    med: dict[str, float] = {
        str(k): float(v) for k, v in thr.groupby("config")["requests_per_s"].median().items()
    }
    lat_rows: list[dict[str, Any]] = []
    for point in exp.latency_points:
        ref = max(med, key=lambda k: med[k]) if point.ref == "best" else point.ref
        rps = med[ref] * point.load
        for cfg in exp.configs:
            opts = replace(EngineOptions(), **cfg.options)  # type: ignore[arg-type]
            log.info("serving.latency", config=cfg.name, rps=round(rps, 2))
            rows = asyncio.run(_latency(backend_for(cfg.backend), opts, groups, exp, rps))
            lat_rows.extend({"config": cfg.name, "point": f"{point.load}x{point.ref}",
                             **r} for r in rows)  # fmt: skip

    base = exp.configs[0].name
    qrows = []
    for name, values in quality.items():
        cmp = compare(quality[base], values, seed=exp.seed, resamples=10_000)
        qrows.append({"config": name, "ndcg@10": float(np.mean(values)), "diff_vs_base": cmp.diff,
                      "ci_low": cmp.ci_low, "ci_high": cmp.ci_high, "p_value": cmp.p_value,
                      "within_tolerance": abs(cmp.diff) <= exp.quality_tolerance})  # fmt: skip
    thr.to_csv(out / "throughput.csv", index=False)
    pd.DataFrame(lat_rows).to_csv(out / "latency.csv", index=False)
    pd.DataFrame(qrows).to_csv(out / "quality.csv", index=False)
    pd.DataFrame({"query_id": qids, **quality}).to_parquet(out / "quality_per_query.parquet")
    write_json(out / "workload.json", {
        "requests": len(groups), "items": sum(len(d) for _, d in groups),
        "mean_items_per_request": float(np.mean([len(d) for _, d in groups])),
        "hourly_cost_usd": exp.hourly_cost_usd, "hourly_cost_source": exp.hourly_cost_source,
    })  # fmt: skip
    return out
