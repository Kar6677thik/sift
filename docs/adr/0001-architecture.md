# ADR-0001: Clean architecture with pluggable strategies

- Status: accepted
- Date: 2026-12-07

## Context

Sift has many interchangeable parts that the experiments must swap one at a time: negative
sampling strategies, ANN backends, rerankers, serving optimisations and text compressors. The
benchmarks are only meaningful if swapping one part leaves everything else identical.

## Decision

- Layers `domain` → `application` → `adapters` / `serving` → `entrypoints`, with inner layers
  never importing outer ones; `bootstrap.py` is the only composition root.
- `domain` holds pure policies and numeric code (metrics, significance tests, fusion, negative
  sampling, text compression). numpy is allowed there because the domain is numeric.
- `application` defines small ports (`typing.Protocol`): `QueryEncoder`, `ItemEncoder`,
  `VectorIndex`, `LexicalRetriever`, `PairScorer`, `ArtifactStore`, `Clock`.
- Each experiment variant is a strategy class selected by a YAML config in `experiments/`;
  configs are the unit that results trace back to.
- `serving/` is its own package: the micro-batcher and optimisation stages are infrastructure
  around a `PairScorer`, not domain logic.
- An import-linter-style test (`tests/unit/test_architecture.py`) fails if a layer imports an
  outer one.

## Alternatives

- One script per experiment: fastest to start, but variants drift and comparisons stop being
  like-for-like.
- A framework (Haystack, LlamaIndex): hides the serving internals this project exists to measure.

## Consequences

- More files and protocols than a notebook; contract tests keep adapters interchangeable.
- Heavy libraries (torch, transformers, faiss) appear only in `adapters/` and `serving/`, so
  domain and application tests run in well under a second.
