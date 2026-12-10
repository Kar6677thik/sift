# Sift

Two-stage neural product search, built and measured end to end on public data.

[![ci](https://github.com/Kar6677thik/sift/actions/workflows/ci.yml/badge.svg)](https://github.com/Kar6677thik/sift/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
[![License: MIT](https://img.shields.io/badge/license-MIT-2f70bb)](LICENSE)

Sift answers a product query in two steps, the way production search engines do. A cheap first stage (a two-tower embedding model with an approximate nearest-neighbour index, plus BM25) pulls a few hundred candidates out of 482,105 Amazon products. An expensive cross-encoder then reranks the top 50. Around that pipeline the project measures which engineering choices matter: negative sampling for the retriever, ANN index types, reranker serving optimisations, and compressing either the model or its input. Every quality claim carries a paired significance test, and every number links to its raw data.

**At a glance** (Amazon ESCI benchmark; the hybrid and negative-sampling rows use the 8,956-query test split, and the other rows use the query and request samples their results notes state; `*` marks a difference that is significant after Holm correction):

| What was tested | Result |
|---|---|
| Hybrid retrieval (dense + BM25, fused) | NDCG@10 0.3582, +0.0221\* over dense alone; 0.4054 after reranking |
| Negative sampling for the retriever | ESCI "Irrelevant" labels best (+0.0097\* NDCG@10); unfiltered BM25 hard negatives hurt (−0.0101\* vs random) |
| ANN index (FAISS, CPU) | HNSW keeps 0.9666 recall@10 at 3,767 queries/s; IVF-PQ plateaus at 0.5655 recall |
| Reranker serving optimisations (T4 GPU) | 4.17× throughput over a naive engine, quality unchanged; `gc.freeze` a null result |
| Context vs model compression | Truncating items to 48 words: 2.77× faster, no significant loss; a smaller model: 1.21×, −0.0153\* |
| End-to-end `/search` under load | p99 568.9 ms at 10 req/s; stage deadlines degrade gracefully to 50 req/s, collapse at 100 req/s |

> **Scope.** Single node, Kaggle T4 GPU and 4-vCPU CPU sessions, a 22M-parameter MiniLM and a 0.6B Qwen3 reranker. The numbers are relative speedups and quality deltas on this hardware, not production absolutes.

## Contents

- [Problem](#1-problem)
- [Architecture](#2-architecture)
- [Quick start](#3-quick-start)
- [Results](#4-results)
- [Design decisions](#5-design-decisions)
- [Limitations](#6-limitations)
- [Roadmap](#7-roadmap)
- [Repository layout](#repository-layout)
- [Development](#development)
- [References](#references)

## 1. Problem

Product search has to narrow hundreds of thousands of items to a handful in tens of milliseconds. Production systems split the work into a cheap first stage and an expensive reranker, and most of the engineering goes into making each stage cheap enough. Sift rebuilds that pipeline at small scale to measure which pieces actually matter. It follows two published systems:

- **Airbnb, *Embedding-Based Retrieval for Airbnb Search***: a two-tower model whose item embeddings are computed offline in batch, so only the query tower runs online. Random negatives "made the problem too easy", so Airbnb drew negatives from homes users saw but did not book. Sift's analogue is ESCI's explicit Irrelevant labels and BM25-mined hard negatives ([ADR-0004](docs/adr/0004-negative-sampling-ablation.md)).
- **LinkedIn's MLSys 2026 paper on serving a small-LLM cross-encoder for semantic job search**: serving-engine fixes for a prefill-only workload (batch tokenisation, skipping the decode loop, fewer CPU–GPU syncs, `gc.freeze()` against 100–300 ms garbage-collection stalls, in-batch shared-prefix KV reuse), and the finding that document summarisation beats model pruning on the quality/throughput trade-off. Sift reproduces each fix as a toggle and tests the compression claim.

The data is the English subset of the **Amazon Shopping Queries Dataset (ESCI)** (Reddy et al., 2022, [arXiv:2206.06588](https://arxiv.org/abs/2206.06588)): 482,105 products with graded Exact, Substitute, Complement and Irrelevant judgements.

## 2. Architecture

The code follows a clean architecture ([ADR-0001](docs/adr/0001-architecture.md)): `domain` ← `application` ← `adapters` / `serving` ← `entrypoints`, wired only in `bootstrap.py`. Negative strategies, ANN backends, scorers and serving optimisations are pluggable strategies behind small protocols.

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

A request takes one of three paths:

- **Default**: query tower → ANN search → rerank. Fusion is skipped.
- **Hybrid** (`hybrid=true`): BM25 runs as well, and reciprocal rank fusion (RRF) merges the two candidate lists before the rerank.
- **Fallback**: if the dense path fails, BM25 answers alone.

Every stage has its own deadline and a degraded mode. If the reranker is down or late, results come back in first-stage order. If the ANN path is down, BM25 answers. If both first stages are down, the service returns 503. Each response lists the skipped stages in `degraded` ([design §5](docs/design.md#5-failure-modes)). API contracts, the latency budget and capacity estimates are in [`docs/design.md`](docs/design.md). The compressed item texts are an offline M5 experiment; the service reranks the catalogue text as is.

## 3. Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/) **0.13.7** (pinned by `required-version` in `pyproject.toml`; other versions refuse to run) and make.

### Run the demo service

Demo mode needs no model downloads. It serves a bundled 40-item catalogue with a hashing encoder and BM25, so it runs on any laptop:

```bash
make setup   # locked environment and git hooks
make up      # /search on :8000 in demo mode; stays in the foreground
```

Open <http://localhost:8000> for the search console, or query the API from a second terminal:

```bash
curl 'localhost:8000/search?q=coffee%20mug&k=3&hybrid=true'
```

The response lists the ranked results, the milliseconds each stage took (`timings_ms`) and the stages that were skipped (`degraded`). The [two-minute walkthrough](docs/demo.md) covers validation, health checks and metrics.

### Run the full stack

The full stack serves the real catalogue with the bge-small query tower, an HNSW index, BM25 and the MiniLM reranker. Building the index embeds 482,105 products, which took 831 s on a T4 GPU ([M6 note](docs/results/m6-e2e.md)); use a GPU machine for that step:

```bash
# shopping_queries_dataset_{examples,products}.parquet from amazon-science/esci-data
mkdir -p data/esci   # put the two parquet files here
uv run sift prepare                          # prints the dataset digest
uv run sift index --dataset dataset_digest   # prints the index digest
SIFT_DATASET=dataset_digest SIFT_INDEX=index_digest uv run sift serve
```

Replace `dataset_digest` and `index_digest` with the values the first two commands print. Every setting is an environment variable with the `SIFT_` prefix; see [`.env.example`](.env.example).

### Check and reproduce

```bash
make check       # lint, strict types, tests with the coverage gate
make reproduce   # regenerate every results table and plot from results/
make bench       # publish HEAD to Kaggle and start every benchmark kernel
make help        # every target
```

`make bench` needs the Kaggle CLI with your own API key, `KAGGLE_USER=your_kaggle_username`, a clean checkout whose HEAD is pushed, and permission to push tags to `origin`: each run pins its source with a `run/<sha7>` tag. Kubernetes manifests (`deploy/k8s`: image by digest, probes, PodDisruptionBudget, default-deny NetworkPolicy) are deployed to a kind cluster and smoke-tested in CI; the Grafana dashboard is `deploy/grafana/sift-search.json`.

## 4. Results

All numbers below are copied from generated tables. Each section links to its results note, which links the raw data, commit, config, seed and hardware manifest. Test-split retrieval uses 8,956 queries over the 482,105-item catalogue (every product the US ESCI examples reference). Δ values are paired differences with bootstrap 95% confidence intervals; `*` marks a Holm-adjusted p < 0.05 ([ADR-0003](docs/adr/0003-evaluation-protocol.md)).

### Retrieval baselines ([M1 note](docs/results/m1-baselines.md))

Hybrid retrieval beats either single retriever, and the advantage survives reranking.

| first stage | NDCG@10 | Recall@100 | NDCG@10 after MiniLM rerank |
|---|---|---|---|
| BM25 | 0.3194 | 0.5815 | 0.3931 |
| zero-shot bge-small | 0.3361 | 0.6127 | 0.3971 |
| hybrid (RRF) | 0.3582 | 0.6570 | **0.4054** |

Against zero-shot dense retrieval, hybrid gains +0.0221 [+0.0188, +0.0255]\* NDCG@10; after reranking it still leads BM25+rerank by +0.0123 [+0.0107, +0.0140]\*.

### Negative sampling for the retriever ([M2 note](docs/results/m2-negatives.md))

Labelled negatives win by a small margin, and unfiltered BM25 hard negatives are a negative result. The table shows bge-small fine-tuned for one epoch on 8,000 queries with five negative strategies, three seeds each (across-seed means; Δ uses seed-averaged per-query scores).

| negatives | NDCG@10 | Recall@100 | Δ NDCG@10 vs zero-shot |
|---|---|---|---|
| ESCI Irrelevant labels | **0.3458** | **0.6317** | +0.0097 [+0.0063, +0.0131]\* |
| random | 0.3425 | 0.6300 | +0.0064 [+0.0031, +0.0098]\* |
| in-batch only | 0.3414 | 0.6285 | +0.0052 [+0.0020, +0.0086]\* |
| BM25 hard, cross-encoder filtered | 0.3406 | 0.6261 | +0.0044 [+0.0010, +0.0080] |
| BM25 hard | 0.3324 | 0.6169 | −0.0037 [−0.0073, −0.0001] |

Unfiltered BM25 hard negatives are worse than random (−0.0101\*); filtering out likely false negatives recovers +0.0081\*. After MiniLM reranking (seed 1) all strategies land within 0.0029 NDCG@10 of each other, and none differs significantly from zero-shot + rerank (0.3971).

### ANN indexes ([M2 ANN note](docs/results/m2-ann.md))

HNSW is the practical choice: 0.9666 recall@10 at 8.8× the batch throughput of exact search.

| index (482k × 384-d, top 100, FAISS CPU) | recall@10 vs exact | batch QPS (4 threads) | single-query p99 | serialized size |
|---|---|---|---|---|
| flat | 1.0000 | 429 | 63.7 ms | 706 MiB |
| HNSW M=32, efSearch 128 | 0.9666 | 3,767 | 1.1 ms | 831 MiB |
| IVF-PQ 2048 lists, 48×8-bit, nprobe 256 | 0.5655 | 1,014 | 3.8 ms | 29 MiB |

IVF-PQ's recall stays at 0.5655 or below across nprobe 32–256 (of 2,048 lists): a negative result for this code size.

### Reranker serving ([GPU note](docs/results/m3-serving-gpu.md), [CPU note](docs/results/m4-serving-cpu.md))

Each optimisation is added one at a time; on a T4 the full stack reaches 4.17× the naive engine's throughput with no quality change.

| MiniLM-L6 on a T4 (fp32 unless stated) | pairs/s | vs naive | NDCG@10 Δ |
|---|---|---|---|
| naive | 186 | 1.00× | — |
| + batched forward | 343 | 1.85× | 0 |
| + batch tokenisation | 348 | 1.87× | 0 |
| + cross-request micro-batching | 320 | 1.73× | 0 |
| + length buckets | 368 | 1.98× | 0 |
| + `gc.freeze` | 369 | 1.99× | 0 |
| + fp16 (2.10× over the fp32 stack) | 774 | 4.17× | −0.0003 [−0.0006, −0.0001], not significant |

What the ablation shows:

- **Micro-batching** alone costs throughput; length buckets turn it into a gain.
- **`gc.freeze` is a null result here**: the median over repetitions of each run's longest GC pause is at most 1.0 ms in every row, and the longest single pause in any repetition is 2.65 ms. The 100–300 ms stalls LinkedIn reported did not occur in these runs.
- **Under open-loop load** at 19.4 req/s the naive engine is over capacity (p99 34.4 s); the full stack with fp16 holds p99 at 446 ms.
- **Qwen3-Reranker-0.6B (T4, fp16)**: the full stack reaches 1.51× (22.6 → 34.1 pairs/s). Shared-prefix KV reuse alone gives 1.15× over the single-forward path; skipping `generate` adds almost nothing because there is no decode loop to skip. No configuration changes NDCG@10 significantly.
- **CPU (4 vCPU)**: batching slows MiniLM (0.86–0.87× of naive). ONNX fp32 is 0.87× of naive and 0.89× of the PyTorch stack it replaces (14.0 vs 15.7 pairs/s). Only dynamic INT8 helps: 1.09× of naive, Δ NDCG@10 −0.0007 (CI includes 0).

### Context vs model compression ([M5 note](docs/results/m5-compression.md))

Shrinking the reranker's input beats shrinking the reranker. Every row scores the same 1,000 test requests (paired), with MiniLM-L6 fp16 on full text as the reference; `*` is Holm-adjusted over all 45 pairs.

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

What the comparison shows:

- **Context compression beats model compression**: truncating items to 48 words is 2.77× faster with no significant loss, while the smaller L2 model is only 1.21× faster and loses 0.0153. This matches the direction of LinkedIn's finding at our scale.
- **Zero-shot LLM summaries do not pay off**: they lose as much as titles alone and cost 970 s of offline GPU time. LinkedIn's summariser was trained with reinforcement learning against the ranker; ours is not.
- **Only the 0.6B Qwen reranker** is significantly better than L6, at about 22× the cost per pair.

![NDCG@10 against cost per million pairs for each reranker configuration](results/m5-compression-gpu/20261208T082257Z/pareto.png)

### End-to-end `/search` under load ([M6 note](docs/results/m6-e2e.md))

The reranker sets capacity, and the stage deadlines keep the service answering well past it. The setup is one process on a T4: bge-small query tower, HNSW over 482k items, and MiniLM-L6 fp16 reranking the top 50 with a 500 ms deadline. Load is open-loop Poisson, 3 × 60 s per rate, with latency measured from each request's scheduled arrival. Latency percentiles cover HTTP 200 responses only (per repetition, median of 3), so the 100 req/s row excludes its 7,818 non-200 requests.

| offered req/s | p50 ms | p99 ms | responses degraded | non-200 |
|---|---|---|---|---|
| 10 | 245.4 | 568.9 | 12.8% (rerank deadline) | 0 |
| 25 | 545.5 | 738.5 | 97.5% (rerank skipped) | 0 |
| 50 | 1,137.4 | 1,655.4 | 99.9% (96% BM25 fallback without rerank) | 2 |
| 100 | 51,476.5 | 138,488.5 | — | 7,818 |

The reranker's capacity is about 15–17 req/s (50 pairs per request at 774–838 pairs/s). Up to 50 req/s the deadlines keep all but 2 requests answered, first by skipping the reranker and then the dense stages. At 100 req/s the single process collapses because nothing limits admission; an admission limit is on the roadmap.

## 5. Design decisions

Each significant decision is recorded as an architecture decision record (ADR) with its context, alternatives and consequences.

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-architecture.md) | Clean architecture with pluggable strategies |
| [0002](docs/adr/0002-compute.md) | Kaggle T4 for all heavy work; laptop for development only |
| [0003](docs/adr/0003-evaluation-protocol.md) | Evaluation protocol: paired randomisation tests, bootstrap CIs, Holm correction |
| [0004](docs/adr/0004-negative-sampling-ablation.md) | Negative-sampling ablation protocol and its compute budget |
| [0005](docs/adr/0005-deployment.md) | Kustomize manifests, image by digest, kind smoke test in CI |
| [0006](docs/adr/0006-licences.md) | Licences of data and model weights |
| [0007](docs/adr/0007-search-console.md) | A static search console served by the API, with no build step |

## 6. Limitations

These limits bound what the numbers above can claim:

- **Hardware**: one Kaggle T4 and 4 vCPU per session, on shared hosts. Absolute throughput and latency depend on the host; the ratios between configurations are the result.
- **Scale**: a 482k-item catalogue and models of 22M–600M parameters. LinkedIn's absolute numbers (H100s, millions of items per second) are not comparable.
- **Training budget**: the M2 ablation trains on a fixed 8,000-query subset with fp16 and 128-token inputs, because the full-size run did not fit Kaggle's 12-hour session ([ADR-0004](docs/adr/0004-negative-sampling-ablation.md) amendment). It compares strategies under that budget, not at convergence.
- **Open-loop windows** are 30 s in the serving ablation. For the slow Qwen reranker that is 19–27 requests per repetition, so its p99 is close to the maximum.
- **Cost columns** convert measured throughput at an assumed cloud list price; they are not measured bills.
- **Native code**: there is no C++ path. The project rules allow one only when a profile shows a Python-side hotspot, and no profile has been taken on the target hardware yet.
- **Licences**: the MS MARCO-trained cross-encoders inherit MS MARCO's research-oriented terms, so Sift uses them for research benchmarking only ([ADR-0006](docs/adr/0006-licences.md)).

## 7. Roadmap

Milestone status is tracked in [`docs/roadmap.md`](docs/roadmap.md); all seven milestones (M0–M6) are done. Next:

- Admission control in front of the stage deadlines (shed with 503 + `Retry-After`), so overload produces fast rejections instead of the 100 req/s collapse measured in M6.
- Truncated item text (M5's best trade) in the served reranker path, to raise capacity.
- Re-score IVF-PQ shortlists with full vectors to test whether the recall plateau comes from the quantiser.
- A label-aware in-batch negative mask ([ADR-0004](docs/adr/0004-negative-sampling-ablation.md) consequence).
- Distil the LLM summariser against the reranker (the brief's stretch goal).

## Repository layout

The source tree follows the architecture's layers; experiments, results and their analysis sit beside it:

```text
src/sift/
  domain/        entities, metrics, statistics, negative strategies (no I/O)
  application/   use cases: search, evaluation, training, index build
  adapters/      FAISS, BM25, sentence-transformers, ESCI, artifact store
  serving/       reranker engine: micro-batcher, length buckets, backends
  entrypoints/   FastAPI app and search console, Typer CLI, experiment runners
  bootstrap.py   composition root: the only place that builds adapters
experiments/     one YAML config per experiment
results/         raw results per run, with manifest, config and seed
analysis/        scripts that turn raw results into tables and plots
deploy/          Dockerfile inputs, k8s manifests, Grafana, Kaggle runner
docs/            design, ADRs, roadmap, results notes, demo script
```

## Development

Changes go through short-lived branches and pull requests, and CI must pass before a merge. `make check` runs what CI's check job runs: ruff, mypy in strict mode, and pytest with an 85% coverage gate on `domain/` and `application/`. `make setup` installs the pre-commit hooks. Benchmarks run on Kaggle (`make bench`), never on a laptop, and every reported number must trace to a committed raw result.

The code is released under the [MIT License](LICENSE). The ESCI data and the model weights keep their own licences ([ADR-0006](docs/adr/0006-licences.md)).

## References

- Airbnb. *Embedding-Based Retrieval for Airbnb Search*.
- LinkedIn. MLSys 2026 paper on serving a small-LLM cross-encoder for semantic job search.
- C. K. Reddy et al. *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search*. 2022. [arXiv:2206.06588](https://arxiv.org/abs/2206.06588).
- G. V. Cormack, C. L. A. Clarke, S. Buettcher. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. SIGIR 2009.
- Y. A. Malkov, D. A. Yashunin. *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*. IEEE TPAMI, 2020.
- H. Jégou, M. Douze, C. Schmid. *Product Quantization for Nearest Neighbor Search*. IEEE TPAMI, 2011.
- J. Johnson, M. Douze, H. Jégou. *Billion-Scale Similarity Search with GPUs* (FAISS). IEEE Transactions on Big Data, 2019.
- M. D. Smucker, J. Allan, B. Carterette. *A Comparison of Statistical Significance Tests for Information Retrieval Evaluation*. CIKM 2007.
- L. Gao, Y. Zhang, J. Han, J. Callan. *Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup* (GradCache). RepL4NLP 2021.
- Y. Qu et al. *RocketQA: An Optimized Training Approach to Dense Passage Retrieval for Open-Domain Question Answering*. NAACL 2021.
- S. Xiao et al. *C-Pack: Packaged Resources To Advance General Chinese Embedding* (bge models). 2023.
- B. Jacob et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR 2018.
