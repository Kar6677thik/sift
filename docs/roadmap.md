# Roadmap

Each milestone ends with a green `make check`, a PR and a short results note in
`docs/results/`.

| Milestone | Scope | Status |
|---|---|---|
| M0 Skeleton | tooling, CI, ADR-0001/0002, design doc | done (#1) |
| M1 Baselines | ESCI pipeline, artifact versioning, BM25 + zero-shot, evaluation harness with significance tests | code done (#4); Kaggle T4 run in progress |
| M2 Retriever | two-tower training with negatives a–e, offline item tower, ANN indexes, recall-vs-QPS | code done (#5); Kaggle T4 runs in progress |
| M3 Reranker serving | baseline engine, optimisations 1–4 (batch tokenise, micro-batch + buckets, single forward, gc.freeze) | code done (#6); Kaggle T4 run queued |
| M4 Advanced serving | shared-prefix KV reuse, ONNX/int8, native path only if profiling justifies it | code done (#7); Kaggle CPU run in progress |
| M5 Compression | context vs model compression, Pareto plot | code done (#8); Kaggle T4 run pending |
| M6 Ship | `/search` service, load test, k8s manifests, Grafana dashboard, README, demo | code done (#9); e2e run pending, README after results |

## Deviations from the brief

- Megatron (GTX 1050) is unavailable; all GPU work runs on Kaggle T4 (ADR-0002).
- k3s on Megatron becomes manifests validated on a kind cluster in CI (ADR-0002).
- No native (C++) path yet: CLAUDE.md allows one only when a profile shows a Python-side
  hotspot, and no profile has been taken on the target hardware so far.
- `hnswlib` is optional in the brief and skipped: FAISS HNSW covers the graph index.
