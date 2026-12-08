# Roadmap

Each milestone ends with a green `make check`, a PR and a short results note in
`docs/results/`.

| Milestone | Scope | Status |
|---|---|---|
| M0 Skeleton | tooling, CI, ADR-0001/0002, design doc | done (#1) |
| M1 Baselines | ESCI pipeline, artifact versioning, BM25 + zero-shot, evaluation harness with significance tests | done (#4); T4 results (#12) |
| M2 Retriever | two-tower training with negatives a–e, offline item tower, ANN indexes, recall-vs-QPS | code done (#5); ANN results (#12); negative-sampling ablation re-running under the ADR-0004 budget (#11) |
| M3 Reranker serving | baseline engine, optimisations 1–4 (batch tokenise, micro-batch + buckets, single forward, gc.freeze) | done (#6); T4 results (#12) |
| M4 Advanced serving | shared-prefix KV reuse, ONNX/int8, native path only if profiling justifies it | done (#7); CPU results (#10) |
| M5 Compression | context vs model compression, Pareto plot | done (#8); T4 results in `docs/results/m5-compression.md` |
| M6 Ship | `/search` service, load test, k8s manifests, Grafana dashboard, README, demo | done (#9, #13); e2e results in `docs/results/m6-e2e.md` |

## Deviations from the brief

- Megatron (GTX 1050) is unavailable; all GPU work runs on Kaggle T4 (ADR-0002).
- k3s on Megatron becomes manifests validated on a kind cluster in CI (ADR-0002).
- No native (C++) path yet: CLAUDE.md allows one only when a profile shows a Python-side
  hotspot, and no profile has been taken on the target hardware so far.
- `hnswlib` is optional in the brief and skipped: FAISS HNSW covers the graph index.
