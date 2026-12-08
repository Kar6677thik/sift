# Sift

Two-stage neural product search on public data: a two-tower retriever with a negative-sampling
ablation, a reranker serving engine with a one-optimisation-at-a-time ablation, a context-vs-model
compression study, and a `/search` service with Kubernetes manifests and a Grafana dashboard.
Every quality claim carries a paired significance test.

> **Scope.** Single node, Kaggle T4 GPU and 4-vCPU CPU sessions, a 22M-parameter MiniLM and a
> 0.6B Qwen3 reranker. The numbers are relative speedups and quality deltas on this hardware,
> not production absolutes and not LinkedIn- or Airbnb-scale results.

## 1. Problem

Product search has to narrow hundreds of thousands of items to a handful in tens of
milliseconds. Production systems split the work into a cheap first stage and an expensive
reranker, and most of the engineering goes into making each stage cheap enough. Sift rebuilds
that pipeline at small scale to measure which pieces actually matter. It follows two published
systems:

- **Airbnb, *Embedding-Based Retrieval for Airbnb Search*.** A two-tower model; item embeddings
  are computed offline in batch and only the query tower runs online. Random negatives "made the
  problem too easy", so negatives come from homes users saw but did not book. Sift's analogue is
  ESCI's explicit Irrelevant labels and BM25-mined hard negatives (ADR-0004).
- **LinkedIn's MLSys 2026 paper on serving a small-LLM cross-encoder for semantic job search.**
  It reports serving-engine fixes for a prefill-only workload (batch tokenisation, skipping the
  decode loop, fewer CPU–GPU syncs, `gc.freeze()` against 100–300 ms GC stalls, in-batch
  shared-prefix KV reuse) and finds that document summarisation beats model pruning on the
  quality/throughput trade-off. Sift reproduces each fix as a toggle and tests the compression
  claim.

Data: the English subset of the **Amazon Shopping Queries Dataset (ESCI)** (Reddy et al., 2022,
[arXiv:2206.06588](https://arxiv.org/abs/2206.06588)): 482,105 products and graded
Exact/Substitute/Complement/Irrelevant judgements.

## 2. Architecture

Clean architecture (ADR-0001): `domain` ← `application` ← `adapters` / `serving` ←
`entrypoints`, wired only in `bootstrap.py`. Routing, scoring, negative strategies, ANN backends
and serving optimisations are pluggable strategies behind small protocols.

```mermaid
flowchart LR
  subgraph offline["Offline (batch, Kaggle GPU)"]
    D[ESCI parquet] --> P[prepare: clean, split, hash]
    P --> T[train query+item towers<br/>negative strategy a–e]
    T --> E[item tower: embed catalogue]
    E --> I[build ANN index<br/>flat / HNSW / IVF-PQ]
    P --> B[build BM25 index]
    P --> C[M5 experiment only:<br/>compress item texts<br/>title / trunc / extractive / LLM]
  end
  subgraph online["Online: GET /search"]
    Q[query] --> QT[query tower]
    QT --> ANN[ANN top-K]
    Q -.->|"hybrid=true or dense down"| BM[BM25 top-K]
    ANN -->|"default: dense only"| R[reranker engine<br/>micro-batcher + stages]
    ANN -.->|hybrid| F[RRF fusion<br/>hybrid, or BM25 alone<br/>when dense fails]
    BM -.-> F
    F -.-> R
    R --> O[results + per-stage timings]
  end
  I -. load .-> ANN
  B -. load .-> BM
```

By default `/search` runs the dense path (query tower → ANN → rerank) and skips fusion; BM25
and RRF run with `hybrid=true`, or on BM25 alone as the fallback when dense fails. Demo mode
(`make up`) configures no reranker, so its responses are first-stage order. The compressed item texts are an
offline M5 experiment; the service reranks the catalogue text as is.

Every stage has a deadline and a degraded mode: reranker down → first-stage order; ANN down →
BM25; both down → 503. Responses list what was skipped in `degraded`
([design §5](docs/design.md#5-failure-modes)). API contracts, the latency budget and capacity
estimates are in [`docs/design.md`](docs/design.md).

## 3. Quick start

Requires Python 3.12, [uv](https://docs.astral.sh/uv/) **0.13.7** (pinned by `required-version` in
`pyproject.toml`; other versions refuse to run) and make.

```bash
make setup     # locked environment + git hooks
make up        # /search on :8000 in demo mode: bundled 40-item catalogue, no model downloads
# in a second terminal (make up stays in the foreground):
curl 'localhost:8000/search?q=running%20shoes&k=3'
make check     # lint, strict types, tests with the coverage gate
make reproduce # regenerate every results table and plot from results/
make bench     # publish HEAD to Kaggle and start every benchmark kernel (see below)
make help      # every target
```

`make bench` needs the Kaggle CLI with your own API key, `KAGGLE_USER=<your-username>` (the
default is the author's account), a clean checkout whose HEAD is pushed, and permission to push
tags to `origin`: each run pins its source with a `run/<sha7>` tag.

A two-minute walkthrough of the service is in [`docs/demo.md`](docs/demo.md). Kubernetes
manifests (`deploy/k8s`, image by digest, probes, PDB, default-deny NetworkPolicy) are deployed
to a kind cluster and smoke-tested in CI; the Grafana dashboard is `deploy/grafana/sift-search.json`.

## 4. Results

All numbers below are copied from generated tables. Each links to the results note, which links
the raw data, commit, config, seed and hardware manifest. Test-split retrieval uses 8,956 queries
over the 482,105-item catalogue (every product the US ESCI examples reference); Δ are paired
differences with bootstrap 95% CIs, `*` = Holm-adjusted p < 0.05 (ADR-0003).

### Retrieval ([M1 note](docs/results/m1-baselines.md))

| first stage | NDCG@10 | Recall@100 | NDCG@10 after MiniLM rerank |
|---|---|---|---|
| BM25 | 0.3194 | 0.5815 | 0.3931 |
| zero-shot bge-small | 0.3361 | 0.6127 | 0.3971 |
| hybrid (RRF) | 0.3582 | 0.6570 | **0.4054** |

Hybrid beats either single retriever (vs zero-shot: NDCG@10 +0.0221 [+0.0188, +0.0255]\*), and
the advantage survives reranking (vs BM25+rerank: +0.0123 [+0.0107, +0.0140]\*).

### Negative-sampling ablation ([M2 note](docs/results/m2-negatives.md))

bge-small fine-tuned for one epoch on 8,000 queries, five negative strategies × three seeds
(test split, across-seed mean; Δ vs zero-shot uses seed-averaged per-query scores):

| negatives | NDCG@10 | Recall@100 | Δ NDCG@10 vs zero-shot |
|---|---|---|---|
| ESCI Irrelevant labels | **0.3458** | **0.6317** | +0.0097 [+0.0063, +0.0131]\* |
| random | 0.3425 | 0.6300 | +0.0064 [+0.0031, +0.0098]\* |
| in-batch only | 0.3414 | 0.6285 | +0.0052 [+0.0020, +0.0086]\* |
| BM25 hard, cross-encoder filtered | 0.3406 | 0.6261 | +0.0044 [+0.0010, +0.0080] |
| BM25 hard | 0.3324 | 0.6169 | −0.0037 [−0.0073, −0.0001] |

Labelled negatives win by a small margin. Unfiltered BM25 hard negatives are a negative
result: worse than random (−0.0101\*), and filtering likely false negatives recovers +0.0081\*.
After MiniLM reranking (seed 1) all strategies land within 0.0029 NDCG@10 of each other and none
differs significantly from zero-shot + rerank (0.3971).

### ANN indexes ([M2 ANN note](docs/results/m2-ann.md))

| index (482k × 384-d, top 100, FAISS CPU) | recall@10 vs exact | batch QPS (4 threads) | single-query p99 | serialized size |
|---|---|---|---|---|
| flat | 1.0000 | 429 | 63.7 ms | 706 MiB |
| HNSW M=32, efSearch 128 | 0.9666 | 3,767 | 1.1 ms | 831 MiB |
| IVF-PQ 2048 lists, 48×8-bit, nprobe 256 | 0.5655 | 1,014 | 3.8 ms | 29 MiB |

IVF-PQ's recall plateaus near 0.57 across nprobe 32–256 (of 2,048 lists): a negative result for
this code size.

### Reranker serving ([GPU note](docs/results/m3-serving-gpu.md), [CPU note](docs/results/m4-serving-cpu.md))

| MiniLM-L6 on a T4 (fp32 unless stated) | pairs/s | vs naive | NDCG@10 Δ |
|---|---|---|---|
| naive | 186 | 1.00× | — |
| + batched forward | 343 | 1.85× | 0 |
| + batch tokenisation | 348 | 1.87× | 0 |
| + cross-request micro-batching | 320 | 1.73× | 0 |
| + length buckets | 368 | 1.98× | 0 |
| + `gc.freeze` | 369 | 1.99× | 0 |
| + fp16 (2.10× over the fp32 stack) | 774 | 4.17× | −0.0003 [−0.0006, −0.0001], not significant |

- Micro-batching alone costs throughput; length buckets turn it into a gain.
- **`gc.freeze` is a null result here**: the median over repetitions of each run's longest GC
  pause is at most 1.0 ms in every row, and the longest single pause in any repetition is
  2.65 ms. The 100–300 ms stalls reported by LinkedIn did not occur in these runs.
- Under open-loop load at 19.4 req/s the naive engine is over capacity (p99 34.4 s); the full
  stack with fp16 holds p99 at 446 ms.
- **Qwen3-Reranker-0.6B (T4, fp16):** the full stack reaches 1.51× (22.6 → 34.1 pairs/s).
  Shared-prefix KV reuse alone gives 1.15× over the single-forward path; skipping `generate`
  adds almost nothing because there is no decode loop to skip. No configuration changes NDCG@10
  significantly.
- **CPU (4 vCPU):** batching *slows* MiniLM (0.86–0.87× of naive). ONNX fp32 is 0.87× of naive
  and 0.89× of the PyTorch stack it replaces (14.0 vs 15.7 pairs/s). Only dynamic INT8 helps:
  1.09× of naive, Δ NDCG@10 −0.0007 (CI includes 0).

### Context vs model compression ([M5 note](docs/results/m5-compression.md))

Same 1,000 test requests for every row (paired), MiniLM-L6 fp16 on full text as the reference.
`*` = Holm-adjusted over all 45 pairs.

| config | pairs/s | vs reference | NDCG@10 Δ [95% CI] |
|---|---|---|---|
| L6, full text (reference) | 838 | 1.00× | — |
| L6, first 48 words | 2,325 | 2.77× | −0.0046 [−0.0097, +0.0006] |
| L6, extractive summary | 2,188 | 2.61× | −0.0069 [−0.0121, −0.0018] |
| L6, LLM summary (Qwen2.5-0.5B, offline) | 3,116 | 3.72× | −0.0166 [−0.0246, −0.0088]\* |
| L6, title only | 4,088 | 4.88× | −0.0165 [−0.0234, −0.0095]\* |
| MiniLM-L2 (smaller model) | 1,012 | 1.21× | −0.0153 [−0.0214, −0.0093]\* |
| MiniLM-L12 (larger model) | 681 | 0.81× | +0.0018 [−0.0025, +0.0062] |
| Qwen3-Reranker-0.6B | 37.4 | 0.04× | +0.0184 [+0.0099, +0.0269]\* |

- **Context compression beats model compression**: truncating items to 48 words is 2.77× faster
  with no significant loss, while the smaller L2 model is only 1.21× faster and loses 0.0153.
  This matches the direction of LinkedIn's finding at our scale.
- **Zero-shot LLM summaries do not pay off**: they lose as much as titles alone and cost 970 s of
  offline GPU time. LinkedIn's summariser was RL-trained against the ranker; ours is not.
- Only the 0.6B Qwen reranker is significantly better than L6, at about 22× the cost per pair.

![NDCG@10 vs cost](results/m5-compression-gpu/20261208T082257Z/pareto.png)

### End-to-end `/search` ([M6 note](docs/results/m6-e2e.md))

One process on a T4: bge-small query tower, HNSW over 482k items, MiniLM-L6 fp16 reranking the
top 50 with a 500 ms deadline; Poisson load, 3 × 60 s per rate, latency from scheduled arrival.
Latency percentiles cover HTTP 200 responses only (per repetition, median of 3), so the 100 req/s row
excludes its 7,818 non-200 requests.

| offered req/s | p50 ms | p99 ms | responses degraded | non-200 |
|---|---|---|---|---|
| 10 | 245.4 | 568.9 | 12.8% (rerank deadline) | 0 |
| 25 | 545.5 | 738.5 | 97.5% (rerank skipped) | 0 |
| 50 | 1,137.4 | 1,655.4 | 99.9% (96% BM25 fallback without rerank) | 2 |
| 100 | 51,476.5 | 138,488.5 | — | 7,818 |

The reranker sets capacity at about 15–17 req/s (50 pairs per request at 774–838 pairs/s). Up to
50 req/s the deadlines keep all but 2 requests answered, by skipping the reranker and then the dense
stages. At 100 req/s the single process collapses because nothing limits admission; an
admission limit is on the roadmap.

## 5. Design decisions

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-architecture.md) | Clean architecture with pluggable strategies |
| [0002](docs/adr/0002-compute.md) | Kaggle T4 for all heavy work; laptop for development only |
| [0003](docs/adr/0003-evaluation-protocol.md) | Evaluation protocol: paired randomisation tests, bootstrap CIs, Holm correction |
| [0004](docs/adr/0004-negative-sampling-ablation.md) | Negative-sampling ablation protocol and its compute budget |
| [0005](docs/adr/0005-deployment.md) | Kustomize manifests, image by digest, kind smoke test in CI |
| [0006](docs/adr/0006-licences.md) | Licences of data and model weights |

## 6. Limitations

- **Hardware.** One Kaggle T4 and 4 vCPU per session, on shared hosts. Absolute throughput and
  latency depend on the host; the ratios between configurations are the result.
- **Scale.** A 482k-item catalogue and models of 22M–600M parameters. LinkedIn's absolute
  numbers (H100s, millions of items per second) are not comparable.
- **Training budget.** The M2 ablation trains on a fixed 8,000-query subset with fp16 and
  128-token inputs, because the full-size run did not fit Kaggle's 12-hour session (ADR-0004
  amendment). It compares strategies under that budget, not at convergence.
- **Open-loop windows** are 30 s. For the slow Qwen reranker that is 19–27 requests per
  repetition, so its p99 is close to the maximum.
- **Cost columns** convert measured throughput at an assumed cloud list price; they are not
  measured bills.
- **Native code.** No C++ path: CLAUDE.md allows one only when a profile shows a Python-side
  hotspot, and no profile has been taken on the target hardware yet.
- **Licences.** The MS MARCO-trained cross-encoders inherit MS MARCO's research-oriented terms,
  so Sift uses them for research benchmarking only ([ADR-0006](docs/adr/0006-licences.md)).

## 7. Roadmap

Milestone status is tracked in [`docs/roadmap.md`](docs/roadmap.md). Next:

- Admission control in front of the stage deadlines (shed with 503 + `Retry-After`), so
  overload produces fast rejections instead of the 100 req/s collapse measured in M6.
- Truncated item text (M5's best trade) in the served reranker path, to raise capacity.
- Re-score IVF-PQ shortlists with full vectors to test whether the recall plateau is the
  quantiser.
- A label-aware in-batch negative mask (ADR-0004 consequence).
- Distil the LLM summariser against the reranker (the brief's stretch goal).

## References

- Airbnb. *Embedding-Based Retrieval for Airbnb Search*.
- LinkedIn. MLSys 2026 paper on serving a small-LLM cross-encoder for semantic job search.
- C. K. Reddy et al. *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving
  Product Search*. 2022. [arXiv:2206.06588](https://arxiv.org/abs/2206.06588).
- G. V. Cormack, C. L. A. Clarke, S. Buettcher. *Reciprocal Rank Fusion Outperforms Condorcet
  and Individual Rank Learning Methods*. SIGIR 2009.
- Y. A. Malkov, D. A. Yashunin. *Efficient and Robust Approximate Nearest Neighbor Search Using
  Hierarchical Navigable Small World Graphs*. IEEE TPAMI, 2020.
- H. Jégou, M. Douze, C. Schmid. *Product Quantization for Nearest Neighbor Search*. IEEE TPAMI,
  2011.
- J. Johnson, M. Douze, H. Jégou. *Billion-Scale Similarity Search with GPUs* (FAISS). IEEE
  Transactions on Big Data, 2019.
- M. D. Smucker, J. Allan, B. Carterette. *A Comparison of Statistical Significance Tests for
  Information Retrieval Evaluation*. CIKM 2007.
- L. Gao, Y. Zhang, J. Han, J. Callan. *Scaling Deep Contrastive Learning Batch Size under Memory
  Limited Setup* (GradCache). RepL4NLP 2021.
- Y. Qu et al. *RocketQA: An Optimized Training Approach to Dense Passage Retrieval for
  Open-Domain Question Answering*. NAACL 2021.
- S. Xiao et al. *C-Pack: Packaged Resources To Advance General Chinese Embedding* (bge models).
  2023.
- B. Jacob et al. *Quantization and Training of Neural Networks for Efficient
  Integer-Arithmetic-Only Inference*. CVPR 2018.
