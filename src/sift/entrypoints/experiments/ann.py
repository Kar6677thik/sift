"""ANN sweep (M2): recall@k against exact search, batch QPS, single-query latency, build cost.

Recall here is *ANN recall*: the overlap of an index's top-k with exact (flat) top-k for the
same query vectors, which isolates the index from model quality.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import faiss
import numpy as np
import pandas as pd
import structlog

from sift import bootstrap
from sift.adapters.faiss_index import FaissIndex, IndexSpec
from sift.entrypoints.experiments.results import new_result_dir, write_json
from sift.entrypoints.experiments.retrieval import judged_only

if TYPE_CHECKING:
    from pathlib import Path

    from sift.entrypoints.experiments.config import AnnExperiment

log = structlog.get_logger()
PERCENTILES = (50, 95, 99)


def ann_recall(found: np.ndarray, truth: np.ndarray) -> float:
    """Mean |found ∩ truth| / |truth| over queries; ``-1`` (missing-result padding) is ignored."""
    scores = []
    for f, t in zip(found, truth, strict=True):
        ref = {int(x) for x in t.tolist() if x >= 0}
        if ref:
            scores.append(len({int(x) for x in f.tolist() if x >= 0} & ref) / len(ref))
    return float(np.mean(scores)) if scores else 0.0


def run_ann(exp: AnnExperiment, *, dataset_digest: str, store_root: Path, results_root: Path,
            raw_config: dict[str, Any]) -> Path:  # fmt: skip
    """Execute the sweep and write ``sweep.csv`` and ``build.csv``."""
    out = new_result_dir(results_root, exp.name, raw_config | {"dataset_digest": dataset_digest})
    store = bootstrap.artifact_store(store_root)
    ds = bootstrap.dataset(store, dataset_digest)
    queries = ds.queries(exp.split, limit=exp.dataset.query_limit)
    cat = ds.catalogue()
    if exp.dataset.judged_catalogue_only:
        cat = judged_only(cat, [queries])
    enc = bootstrap.encoder(exp.model, query_prefix=exp.query_prefix,
                            batch_size=exp.encode_batch, fp16=exp.encode_fp16)  # fmt: skip
    t0 = time.perf_counter()
    items = enc.encode_items(cat.texts)
    embed_s = time.perf_counter() - t0
    qv = enc.encode_queries(queries.texts)
    del enc
    entry_threads = faiss.omp_get_max_threads()
    try:
        return _sweep(exp, out, items, qv, exp.threads or entry_threads, embed_s, len(cat))
    finally:
        faiss.omp_set_num_threads(entry_threads)  # latency sampling sets 1; don't leak it


def _sweep(exp: AnnExperiment, out: Path, items: np.ndarray, qv: np.ndarray, threads: int,
           embed_s: float, n_items: int) -> Path:  # fmt: skip

    flat = FaissIndex.create(IndexSpec("flat"), items.shape[1])
    flat.add(items)
    faiss.omp_set_num_threads(threads)
    _, truth = flat.search(qv, exp.k)

    builds: list[dict[str, Any]] = []
    sweep: list[dict[str, Any]] = []
    rng = np.random.default_rng(exp.seed)
    lat_idx = rng.choice(len(qv), size=min(exp.latency_queries, len(qv)), replace=False)
    for ic in exp.indexes:
        spec = IndexSpec(ic.kind, ic.hnsw_m, ic.ef_construction, ic.nlist, ic.pq_m, ic.pq_bits)
        faiss.omp_set_num_threads(threads)
        t0 = time.perf_counter()
        index = FaissIndex.create(spec, items.shape[1])
        index.add(items)
        build_s = time.perf_counter() - t0
        builds.append({"index": spec.name(), "build_s": build_s,
                       "memory_bytes": index.memory_bytes(), "threads": threads})  # fmt: skip
        log.info("ann.built", index=spec.name(), seconds=round(build_s, 1))
        for param in ic.sweep:
            index.set_search_param(param)
            for rep in range(exp.repetitions):
                faiss.omp_set_num_threads(threads)
                index.search(qv[:64], exp.k)  # warm-up
                t0 = time.perf_counter()
                _, found = index.search(qv, exp.k)
                batch_s = time.perf_counter() - t0
                faiss.omp_set_num_threads(1)
                lat = []
                for i in lat_idx:
                    t1 = time.perf_counter()
                    index.search(qv[i : i + 1], exp.k)
                    lat.append((time.perf_counter() - t1) * 1e3)
                p = np.percentile(lat, PERCENTILES)
                sweep.append({
                    "index": spec.name(), "kind": ic.kind, "param": param, "rep": rep,
                    "recall@10": ann_recall(found[:, :10], truth[:, :10]),
                    f"recall@{exp.k}": ann_recall(found, truth),
                    "qps_batch": len(qv) / batch_s, "threads": threads,
                    "lat_p50_ms": p[0], "lat_p95_ms": p[1], "lat_p99_ms": p[2],
                })  # fmt: skip
        del index
    pd.DataFrame(sweep).to_csv(out / "sweep.csv", index=False)
    pd.DataFrame(builds).to_csv(out / "build.csv", index=False)
    write_json(out / "timings.json", {
        "embed_catalogue_s": embed_s, "items": n_items, "queries": len(qv),
        # resolved settings the tables depend on, so the run states them without a source lookup
        "k": exp.k, "encode_fp16": exp.encode_fp16,
        # what actually ran: bootstrap.encoder casts to fp16 only on CUDA
        "encode_precision": "fp16" if exp.encode_fp16 and bootstrap.device() == "cuda" else "fp32",
        "batch_threads": threads, "latency_threads": 1,
    })  # fmt: skip
    return out
