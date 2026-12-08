"""Negative-strategy ablation runner (M2).

1. Build the training pool from the train split: Exact positives, E/S/C exclusions, ESCI
   Irrelevant items, BM25 top-``mine_depth`` candidates.
2. Score mined candidates with a cross-encoder; the false-negative threshold is a quantile of
   the same cross-encoder's scores on *dev* Exact pairs (never test).
3. Train one model per (strategy, seed) with identical hyper-parameters.
4. Evaluate every model with the retrieval runner (seed-averaged paired tests).
"""

from __future__ import annotations

import random
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog

from sift import bootstrap
from sift.adapters.st_trainer import TrainSettings, Triple, fine_tune
from sift.application.dataset import QuerySet
from sift.application.retrieve import lexical_run
from sift.domain.model import EsciLabel
from sift.domain.negatives import (
    FilteredMinedNegatives,
    InBatchOnly,
    LabelledNegatives,
    MinedNegatives,
    NegativeStrategy,
    RandomNegatives,
    TrainingPool,
    fallback_rate,
)
from sift.entrypoints.experiments.results import write_json
from sift.entrypoints.experiments.retrieval import judged_only, run_experiment

if TYPE_CHECKING:
    from pathlib import Path

    from sift.adapters.cross_encoder import CrossEncoderScorer
    from sift.application.dataset import Catalogue
    from sift.entrypoints.experiments.config import (
        TrainingExperiment,
    )

log = structlog.get_logger()


def sample_queries(queries: QuerySet, budget: int | None, seed: int) -> QuerySet:
    """A seeded random subset of ``budget`` queries with their judgements (all when None)."""
    if budget is None or budget >= len(queries):
        return queries
    keep = set(random.Random(seed).sample(sorted(queries.ids), budget))
    pairs = [(q, t) for q, t in zip(queries.ids, queries.texts, strict=True) if q in keep]
    return QuerySet(
        ids=[q for q, _ in pairs], texts=[t for _, t in pairs],
        judgements=[j for j in queries.judgements if j.query_id in keep],
    )  # fmt: skip


def build_pool(train: QuerySet, cat: Catalogue, mined: dict[str, list[str]]) -> TrainingPool:
    """Training pool from the train split's judgements."""
    positives: dict[str, list[str]] = {}
    judged: dict[str, set[str]] = {}
    irrelevant: dict[str, list[str]] = {}
    for j in train.judgements:
        if j.label is EsciLabel.IRRELEVANT:
            irrelevant.setdefault(j.query_id, []).append(j.item_id)
        else:
            judged.setdefault(j.query_id, set()).add(j.item_id)
            if j.label is EsciLabel.EXACT:
                positives.setdefault(j.query_id, []).append(j.item_id)
    return TrainingPool(
        positives={q: sorted(v) for q, v in positives.items()},
        judged_non_negative={q: frozenset(v) for q, v in judged.items()},
        catalogue=list(cat.ids),
        irrelevant={q: sorted(v) for q, v in irrelevant.items()},
        mined=mined,
    )


def false_negative_threshold(scorer: CrossEncoderScorer, dev: QuerySet, quantile: float,
                             texts: dict[str, str]) -> float:  # fmt: skip
    """Quantile of cross-encoder scores over dev (query, Exact item) pairs."""
    q_text = dict(zip(dev.ids, dev.texts, strict=True))
    pairs = [(q_text[q], texts[i]) for q in dev.ids for i in sorted(dev.exact(q))]
    return float(np.quantile(scorer.score_pairs(pairs), quantile))


def make_strategy(name: str, depth: int, scores: dict[tuple[str, str], float],
                  threshold: float) -> NegativeStrategy:  # fmt: skip
    """Strategy by name (a–e in the brief)."""
    factories: dict[str, NegativeStrategy] = {
        "random": RandomNegatives(),
        "in-batch": InBatchOnly(),
        "bm25-hard": MinedNegatives(depth=depth),
        "esci-irrelevant": LabelledNegatives(),
        "bm25-hard-filtered": FilteredMinedNegatives(scores, threshold, depth=depth),
    }
    return factories[name]


def run_training(
    exp: TrainingExperiment, *, dataset_digest: str, store_root: Path, results_root: Path,
    raw_config: dict[str, Any],
) -> Path:  # fmt: skip
    """Train every (strategy, seed), then evaluate all of them in one retrieval experiment."""
    store = bootstrap.artifact_store(store_root)
    ds = bootstrap.dataset(store, dataset_digest)
    limit = exp.evaluation.dataset.query_limit
    train = sample_queries(ds.queries("train", limit=limit), exp.train.train_queries, exp.seed)
    dev = ds.queries("dev", limit=limit)
    cat = ds.catalogue()
    if exp.evaluation.dataset.judged_catalogue_only:  # smoke runs
        cat = judged_only(cat, [train, dev, *(ds.queries(s, limit=limit)
                                             for s in exp.evaluation.splits)])  # fmt: skip
    texts = dict(zip(cat.ids, cat.texts, strict=True))
    stats: dict[str, Any] = {"train_queries": len(train)}

    t0 = time.perf_counter()
    bm = bootstrap.bm25(list(cat.texts))
    mined_run = lexical_run("mine", bm, cat, train, exp.mine_depth)
    mined = {q: list(v) for q, v in mined_run.rankings.items()}
    stats["mine_s"] = time.perf_counter() - t0
    del bm
    log.info("training.mined", queries=len(train), seconds=round(stats["mine_s"]))
    pool = build_pool(train, cat, mined)

    scores: dict[tuple[str, str], float] = {}
    threshold = float("inf")
    if "bm25-hard-filtered" in exp.strategies:
        t0 = time.perf_counter()
        scorer = bootstrap.cross_encoder(exp.filter.model, batch_size=256, max_length=256,
                                         fp16=exp.evaluation.rerank is not None
                                         and exp.evaluation.rerank.fp16)  # fmt: skip
        threshold = false_negative_threshold(scorer, dev, exp.filter.positive_quantile, texts)
        q_text = dict(zip(train.ids, train.texts, strict=True))
        keys = [(q, i) for q in pool.positives for i in mined.get(q, [])
                if i not in pool.judged_non_negative.get(q, frozenset())]  # fmt: skip
        values = scorer.score_pairs([(q_text[q], texts[i]) for q, i in keys])
        scores = dict(zip(keys, values, strict=True))
        stats["filter"] = {
            "threshold": threshold,
            "scored_candidates": len(keys),
            "dropped_share": float(np.mean([v >= threshold for v in values])) if values else 0.0,
            "score_s": time.perf_counter() - t0,
        }
        del scorer
        log.info("training.filtered", **stats["filter"])

    prefix = bootstrap.query_prefix(exp.query_prefix)
    q_text = dict(zip(train.ids, train.texts, strict=True))
    settings = TrainSettings(**exp.train.model_dump(exclude={"max_pairs", "train_queries"}))
    model_dirs: dict[tuple[str, int], str] = {}
    stats["strategies"] = {}
    for name in exp.strategies:
        strategy = make_strategy(name, exp.mine_depth, scores, threshold)
        for seed in exp.seeds:
            examples = strategy.examples(pool, random.Random(seed))
            if exp.train.max_pairs is not None:
                examples = examples[: exp.train.max_pairs]
            triples = [
                Triple(prefix + q_text[e.query_id], texts[e.positive],
                       texts[e.negative] if e.negative else "")
                for e in examples
            ]  # fmt: skip
            with store.create("model", {"dataset": dataset_digest, "strategy": name,
                                        "seed": seed, "base": exp.base_model,
                                        "config": exp.model_dump(mode="json")}) as art:  # fmt: skip
                seconds = fine_tune(exp.base_model, triples, art.dir, settings=settings,
                                    seed=seed, device=bootstrap.device())  # fmt: skip
                _drop_checkpoints(art.dir)
            run_name = f"{name}@s{seed}"
            source = _source(name, pool, scores, threshold, exp.mine_depth)
            stats["strategies"][run_name] = {
                "model_digest": art.digest,
                "train_s": seconds,
                "examples": len(examples),
                "fallback_rate": None if source is None else fallback_rate(examples, source),
            }
            log.info("model.trained", run=run_name, digest=art.digest, seconds=round(seconds))
            model_dirs[name, seed] = str(store.path("model", art.digest) / "model")

    # the same plan TrainingExperiment validated before any training started
    out = run_experiment(
        exp.planned_evaluation(lambda name, seed: model_dirs[name, seed]),
        dataset_digest=dataset_digest, store_root=store_root, results_root=results_root,
        raw_config=raw_config,
    )  # fmt: skip
    write_json(out / "training.json", stats)
    return out


def _source(name: str, pool: TrainingPool, scores: dict[tuple[str, str], float],
            threshold: float, depth: int) -> dict[str, list[str]] | None:  # fmt: skip
    """The preferred negative source of a strategy, for the fallback-rate diagnostic."""
    if name == "esci-irrelevant":
        return {q: list(v) for q, v in pool.irrelevant.items()}
    if name == "bm25-hard":
        return {q: list(v[:depth]) for q, v in pool.mined.items()}
    if name == "bm25-hard-filtered":
        return {q: [i for i in v[:depth] if scores.get((q, i), float("-inf")) < threshold]
                for q, v in pool.mined.items()}  # fmt: skip
    return None  # random / in-batch: no preferred source


def _drop_checkpoints(directory: Path) -> None:
    import shutil  # noqa: PLC0415

    shutil.rmtree(directory / "checkpoints", ignore_errors=True)
