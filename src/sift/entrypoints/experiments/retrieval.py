"""Retrieval experiment runner (M1 baselines, M2 negative-strategy ablation).

Composes adapters through ``bootstrap``, runs every retriever over the dev and test splits,
optionally reranks, evaluates per query, runs paired significance tests and writes raw results.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import structlog

from sift import bootstrap
from sift.adapters.faiss_index import IndexSpec
from sift.application.dataset import Catalogue, QuerySet
from sift.application.evaluate import Run, pairwise, per_query, summarise
from sift.application.retrieve import dense_run, fused_run, lexical_run, rerank_run
from sift.entrypoints.experiments.results import new_result_dir, write_json

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from sift.adapters.esci import PreparedDataset
    from sift.entrypoints.experiments.config import RetrievalExperiment, RetrieverConfig

log = structlog.get_logger()
RERANK_SUFFIX = "+rerank"


def _embeddings(
    cfg: RetrieverConfig, exp: RetrievalExperiment, cat: Catalogue, store_root: Path,
    dataset_digest: str, timings: dict[str, float],
) -> tuple[Any, np.ndarray]:  # fmt: skip
    """Item tower over the catalogue, cached as a versioned artifact."""
    assert cfg.model is not None  # noqa: S101 - validated by the caller
    enc = bootstrap.encoder(
        cfg.model, query_prefix=cfg.query_prefix, batch_size=exp.encode_batch,
        fp16=exp.encode_fp16,
    )  # fmt: skip
    store = bootstrap.artifact_store(store_root)
    fp16 = exp.encode_fp16 and bootstrap.device() == "cuda"  # effective, as the encoder applies it
    # the ordered item IDs, not just their count: judged-only subsets can share a size
    ids_digest = hashlib.sha256("\n".join(cat.ids).encode()).hexdigest()[:16]
    key = {"dataset": dataset_digest, "items": len(cat), "ids": ids_digest,
           "model": cfg.model, "fp16": fp16}  # fmt: skip
    cache = store_root / "embeddings-index.json"
    known: dict[str, str] = {}
    if cache.is_file():
        try:
            known = json.loads(cache.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            # only a lookup table (one writer per store); the vectors are re-embedded
            log.warning("embeddings.index_unreadable", path=str(cache))
    tag = f"{dataset_digest}:{ids_digest}:{cfg.model}:fp16={fp16}"
    if tag in known:
        vecs = np.load(store.path("embeddings", known[tag]) / "items.npy")
        return enc, vecs
    t0 = time.perf_counter()
    vecs = enc.encode_items(cat.texts)
    timings[f"{cfg.name}.embed_catalogue_s"] = time.perf_counter() - t0
    with store.create("embeddings", key) as art:
        np.save(art.dir / "items.npy", vecs)
    known[tag] = art.digest
    write_json(cache, known)
    return enc, vecs


def judged_only(cat: Catalogue, query_sets: Iterable[QuerySet]) -> Catalogue:
    """Smoke runs: shrink the catalogue to the judged items of the selected queries."""
    keep = {j.item_id for qs in query_sets for j in qs.judgements}
    rows = [i for i, item in enumerate(cat.ids) if item in keep]
    return Catalogue(
        ids=[cat.ids[i] for i in rows],
        titles=[cat.titles[i] for i in rows],
        texts=[cat.texts[i] for i in rows],
    )


def run_experiment(
    exp: RetrievalExperiment, *, dataset_digest: str, store_root: Path, results_root: Path,
    raw_config: dict[str, Any],
) -> Path:  # fmt: skip
    """Execute ``exp`` and return the result directory."""
    out = new_result_dir(results_root, exp.name, raw_config | {"dataset_digest": dataset_digest})
    store = bootstrap.artifact_store(store_root)
    ds: PreparedDataset = bootstrap.dataset(store, dataset_digest)
    splits: dict[str, QuerySet] = {
        s: ds.queries(s, limit=exp.dataset.query_limit) for s in exp.splits
    }
    cat = ds.catalogue()
    if exp.dataset.judged_catalogue_only:
        cat = judged_only(cat, splits.values())
    texts = dict(zip(cat.ids, cat.texts, strict=True))
    timings: dict[str, float] = {}
    runs: dict[str, dict[str, Run]] = {s: {} for s in exp.splits}

    for rc in exp.retrievers:
        log.info("retriever.start", name=rc.name, kind=rc.kind)
        if rc.kind == "bm25":
            t0 = time.perf_counter()
            bm = bootstrap.bm25(list(cat.texts))
            timings[f"{rc.name}.build_s"] = time.perf_counter() - t0
            for s, qs in splits.items():
                t0 = time.perf_counter()
                runs[s][rc.name] = lexical_run(rc.name, bm, cat, qs, exp.k)
                timings[f"{rc.name}.{s}.search_s"] = time.perf_counter() - t0
        elif rc.kind == "dense":
            enc, vecs = _embeddings(rc, exp, cat, store_root, dataset_digest, timings)
            index = bootstrap.vector_index(IndexSpec("flat"), vecs.shape[1])
            index.add(vecs)
            for s, qs in splits.items():
                t0 = time.perf_counter()
                runs[s][rc.name] = dense_run(rc.name, enc, index, cat, qs, exp.k)
                timings[f"{rc.name}.{s}.search_s"] = time.perf_counter() - t0
            del index, vecs
        else:
            for s in exp.splits:
                runs[s][rc.name] = fused_run(rc.name, [runs[s][n] for n in rc.fuse], exp.k)

    if exp.rerank is not None:
        rr = exp.rerank
        scorer = bootstrap.cross_encoder(rr.model, batch_size=rr.batch_size,
                                         max_length=rr.max_length, fp16=rr.fp16)  # fmt: skip
        for s, qs in splits.items():
            for name in rr.apply_to:
                t0 = time.perf_counter()
                new = f"{name}{RERANK_SUFFIX}"
                runs[s][new] = rerank_run(new, runs[s][name], scorer, texts, qs, rr.depth)
                timings[f"{new}.{s}.rerank_s"] = time.perf_counter() - t0

    groups = {r.name: r.seed_group for r in exp.retrievers if r.seed_group}
    _write(out, exp, splits, runs, timings, groups)
    log.info("experiment.done", results=str(out))
    return out


def _group_seeds(
    per_run: dict[str, list[dict[str, float | str]]], groups: dict[str, str]
) -> dict[str, list[dict[str, float | str]]]:
    """Replace runs of one seed group by their per-query mean (training-seed averaging).

    A run reranked from a seeded run (``name+rerank``) joins ``group+rerank``.
    """
    members: dict[str, list[str]] = {}
    out: dict[str, list[dict[str, float | str]]] = {}
    for name, rows_of_run in per_run.items():
        reranked = name.endswith(RERANK_SUFFIX)
        group = groups.get(name.removesuffix(RERANK_SUFFIX))
        if group is None:
            out[name] = rows_of_run
        else:
            members.setdefault(group + (RERANK_SUFFIX if reranked else ""), []).append(name)
    for group, names in members.items():
        rows = []
        for i, first in enumerate(per_run[names[0]]):
            avg: dict[str, float | str] = {"query_id": first["query_id"]}
            for key in first:
                if key != "query_id":
                    avg[key] = sum(float(per_run[n][i][key]) for n in names) / len(names)
            rows.append(avg)
        out[group] = rows
    return out


def _seed_spread(
    split: str, summary: list[dict[str, Any]], groups: dict[str, str]
) -> list[dict[str, Any]]:
    """Across-seed mean and standard deviation of each metric, per seed group.

    Training-seed variation, kept apart from the query-sampling CIs in ``pairwise.csv``.
    """
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in summary:
        name = str(row["run"])
        group = groups.get(name.removesuffix(RERANK_SUFFIX))
        if row["split"] == split and group is not None:
            key = group + (RERANK_SUFFIX if name.endswith(RERANK_SUFFIX) else "")
            by_group.setdefault(key, []).append(row)
    out = []
    for group, rows in by_group.items():
        for metric in rows[0]:
            if metric in {"split", "run", "queries"}:
                continue
            vals = np.array([float(r[metric]) for r in rows])
            out.append({"split": split, "group": group, "metric": metric, "seeds": len(vals),
                        "mean": float(vals.mean()),
                        "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0})  # fmt: skip
    return out


def _write(
    out: Path, exp: RetrievalExperiment, splits: dict[str, QuerySet],
    runs: dict[str, dict[str, Run]], timings: dict[str, float], groups: dict[str, str],
) -> None:  # fmt: skip
    rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    rankings: list[dict[str, Any]] = []
    spread: list[dict[str, Any]] = []
    for s, qs in splits.items():
        per_run = {}
        for name, run in runs[s].items():
            pq = per_query(run, qs)
            per_run[name] = pq
            rows.extend({"split": s, "run": name, **r} for r in pq)
            summary.append({"split": s, "run": name, **summarise(pq)})
            for qid, ranking in run.rankings.items():
                rankings.extend(
                    {"split": s, "run": name, "query_id": qid, "rank": i, "item_id": item}
                    for i, item in enumerate(ranking[: exp.keep_top])
                )
        tested = _group_seeds(per_run, groups)
        spread.extend(_seed_spread(s, summary, groups))
        pairs.extend(
            {"split": s, **asdict(p)}
            for p in pairwise(tested, exp.metrics, seed=exp.seed, resamples=exp.resamples)
        )
    pd.DataFrame(rows).to_parquet(out / "per_query.parquet", index=False)
    pd.DataFrame(rankings).to_parquet(out / "rankings.parquet", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "pairwise.csv", index=False)
    pd.DataFrame(spread).to_csv(out / "seed_spread.csv", index=False)
    write_json(out / "timings.json", timings)
