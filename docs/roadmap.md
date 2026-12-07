# Roadmap

Each milestone ends with a green `make check`, a PR and a short results note in
`docs/results/`.

| Milestone | Scope | Status |
|---|---|---|
| M0 Skeleton | tooling, CI, ADR-0001/0002, design doc | in progress |
| M1 Baselines | ESCI pipeline, artifact versioning, BM25 + zero-shot, evaluation harness with significance tests | planned |
| M2 Retriever | two-tower training with negatives a–e, offline item tower, ANN indexes, recall-vs-QPS | planned |
| M3 Reranker serving | baseline engine, optimisations 1–4 (batch tokenise, micro-batch + buckets, single forward, gc.freeze) | planned |
| M4 Advanced serving | shared-prefix KV reuse, ONNX/int8, native path only if profiling justifies it | planned |
| M5 Compression | context vs model compression, Pareto plot | planned |
| M6 Ship | `/search` service, load test, k8s manifests, Grafana dashboard, README, demo | planned |

## Deviations from the brief

- Megatron (GTX 1050) is unavailable; all GPU work runs on Kaggle T4 (ADR-0002).
- k3s on Megatron becomes manifests validated on a kind cluster in CI (ADR-0002).
- `hnswlib` is optional in the brief and skipped: FAISS HNSW covers the graph index.
