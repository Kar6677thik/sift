# Sift design

Sift is a two-stage product search system: a two-tower retriever narrows a catalogue of about
half a million products to a few hundred candidates, and a cross-encoder or small-LLM reranker
orders the top of that pool. The project reproduces, at small scale, the trends reported by
Airbnb (embedding-based retrieval with hard negatives) and LinkedIn (serving a small-LLM
cross-encoder for prefill-only scoring). See the README for citations.

This document is updated before each milestone. Numbers marked *estimate* are planning numbers;
every measured number lives in `results/` and is linked from the README.

## 1. Requirements

### Functional

| # | Requirement | Milestone |
|---|---|---|
| F1 | Load and clean ESCI (English/US, reduced "Task 1" version); official train/test split plus a dev split carved from train by query id. Every derived artifact is versioned by content hash with a manifest. | M1 |
| F2 | Baselines: BM25 (`bm25s`) and a zero-shot bi-encoder (`BAAI/bge-small-en-v1.5`). | M1 |
| F3 | Evaluation: NDCG@10, Recall@100/500, MRR@10, per-query results saved; paired bootstrap CIs and paired randomisation tests with Holm correction between variants. | M1 |
| F4 | Two-tower fine-tuning with five pluggable negative strategies: random, in-batch only, BM25-mined hard, ESCI-Irrelevant, mined hard with cross-encoder false-negative filtering. | M2 |
| F5 | Offline item tower: a batch job embeds the catalogue and builds the index (emulated nightly rebuild); the online path runs only the query tower. | M2 |
| F6 | ANN indexes behind one port: FAISS flat (ground truth), HNSW, IVF-PQ; efSearch / nprobe sweeps; build time and memory. | M2 |
| F7 | Reranker serving engine with toggleable optimisations, each measured alone and cumulatively. | M3, M4 |
| F8 | Context compression (title-only, truncation, extractive, LLM summary) vs model compression, as a quality/throughput Pareto plot. | M5 |
| F9 | `GET /search?q=&k=` with per-stage timings; `/healthz`, `/readyz`, `/metrics`. | M6 |
| F10 | `make reproduce` regenerates every headline table and plot from committed raw results. | all |

### Non-functional

| Property | Target | Notes |
|---|---|---|
| Retrieval quality | Fine-tuned retriever beats zero-shot on test Recall@100 with p < 0.05 (paired) | hypothesis, not a promise; a null result is reported as such |
| Reranker quality tolerance | each serving optimisation changes NDCG@10 by ≤ 0.005 absolute on the dev rerank set | numerical-equivalence optimisations should be ~0; int8 is the one expected to move it |
| `/search` latency | SLO set **after** the M1/M3 baselines are measured (CLAUDE.md §4). Planning budget below. | |
| Availability (single node) | degrade instead of fail: reranker down → ANN order; ANN down → BM25 | |
| Reproducibility | every number traces to commit, config, seed, manifest | CLAUDE.md §7 |

### Planning latency budget (estimate, T4 GPU, rerank top-50)

| Stage | Budget p99 |
|---|---|
| query tower (bge-small, 1 query) | 15 ms |
| ANN top-500 (HNSW) | 5 ms |
| BM25 top-500 + RRF (hybrid only) | 30 ms |
| fetch item texts | 5 ms |
| rerank top-50 (MiniLM-L6 cross-encoder) | 40 ms |
| total | 100 ms |

## 2. Data

Shopping Queries Dataset (Reddy et al., 2022), `amazon-science/esci-data` pinned at commit
`7916cdf6ab75a462e77f20ab40428a10923998d5`, Apache-2.0.

| File | SHA-256 |
|---|---|
| `shopping_queries_dataset_examples.parquet` | `4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a` |
| `shopping_queries_dataset_products.parquet` | `25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265` |

Measured on the pinned files (`product_locale == "us"`, `small_version == 1`):

| Split | Queries | Judgements | E / S / C / I |
|---|---|---|---|
| train | 20,888 | 419,653 | 181,819 / 147,628 / 19,090 / 71,116 |
| test | 8,956 | 181,701 | 79,708 / 63,563 / 8,099 / 30,331 |
| catalogue (unique judged US products) | | 482,105 | |

- Dev split: 1,000 train queries chosen by a seeded hash of `query_id`; removed from training.
- Gains: E 1.0, S 0.1, C 0.01, I 0.0. Unjudged items have gain 0 (a known bias against retrievers
  that surface good unjudged products; stated as a limitation).
- Retrieval relevance for Recall@k: items labelled **Exact**.
- Two evaluation settings:
  1. **Full retrieval**: rank the whole 482k catalogue; Recall@100/500 and NDCG@10 after rerank.
  2. **Judged rerank (ESCI Task 1)**: rerank only the judged products of each query; NDCG@10.
     This isolates reranker quality and is the setting used for serving and compression ablations.
- Item document text: `title | brand | color | bullet points | description`, HTML stripped,
  whitespace normalised.

## 3. Architecture

Clean architecture (ADR-0001): `domain` ← `application` ← `adapters` / `serving` ←
`entrypoints`, wired only in `bootstrap.py`.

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

### Reranker engine

Requests (`query`, N candidate texts) enter a bounded queue. A micro-batcher collects pairs for
up to `max_wait_ms` or `max_batch` pairs, groups them by token length, runs one forward pass per
bucket on a worker thread, and resolves each request's future. Each optimisation from the brief
is a strategy behind a small protocol so the ablation turns one on at a time:

| Stage | Toggle | Mechanism |
|---|---|---|
| 0 | baseline | one tokenizer call and one forward pass per pair; `.item()` per pair |
| 1 | `batch_tokenize` | one tokenizer call per request |
| 2 | `micro_batch` + `length_buckets` | cross-request batching with a time/size window; sort by length to cut padding |
| 3 | `single_forward` (LLM only) | read yes/no logits from one prefill pass instead of `generate()` |
| 4 | `gc_freeze` | `gc.freeze()` after warm-up; GC pauses recorded via `gc.callbacks` |
| 5 | `prefix_kv` (LLM only) | encode the query prefix once and expand its KV cache across N documents |
| 6 | `onnx_int8` | ONNX Runtime with dynamic int8 quantisation (CPU) |

## 4. API contracts

```
GET /search?q=<text>&k=<1..100>&rerank=<bool, default true>&hybrid=<bool, default false>
200 {"query": str, "results": [{"item_id": str, "title": str, "score": float}],
     "timings_ms": {"encode": f, "ann": f, "bm25": f, "fusion": f, "rerank": f, "total": f},
     "degraded": [str]}
400 invalid q / k          503 no first-stage retriever / overloaded (Retry-After)

POST /rerank   {"query": str (1..512 chars), "documents": [str (<= 4096 chars)] (<= 256)}
               ->  {"scores": [float]}
400 invalid body   411 no Content-Length   413 body > 2 MiB   503 reranker down / overloaded
GET  /healthz  liveness      GET /readyz  a first-stage retriever is loaded      GET /metrics
GET  /info     {"items": int, "encoder": str|null, "index": str|null, "bm25": bool,
                "reranker": str|null, "rerank_depth": int, "candidates": int,
                "deadlines_ms": {stage: int}, "demo": bool}
GET  /         search console (static HTML; files under /ui), ADR-0007
500 any unexpected error (counted in the RED metrics, carries x-request-id)
```

`/readyz` means "can answer `/search`": the ANN path (encoder + index) or BM25 is loaded. A
reranker that failed to load or warm up does not make the pod unready. The pod serves
first-stage order with `"rerank"` in `degraded`, which the dashboard's degraded-rate panel shows.
Taking a whole replica out of rotation because its reranker is down would remove the first-stage
capacity as well.

## 5. Failure modes

| Failure | Behaviour |
|---|---|
| reranker slow (> budget) or raises | return ANN/fusion order, add `"rerank"` to `degraded` |
| reranker queue full | do not enqueue; degrade as above (bounded queue = backpressure) |
| ANN index not configured (`SIFT_INDEX` unset) | start BM25-only: every response has `"dense"` in `degraded`; refuse to start if BM25 is off too |
| ANN index built for another dataset | refuse to start (`ArtifactError`): ANN rows index the catalogue |
| query tower or ANN raises or exceeds its deadline | BM25 only, `degraded: ["dense"]` |
| BM25 raises or exceeds its deadline (hybrid) | dense only, `degraded: ["bm25"]`; 503 if dense failed too |
| reranker fails to load or warm up | start without it; `"rerank"` in `degraded` on every request |
| empty / oversized query | 400; queries truncated to the tokenizer max length |
| artifact hash mismatch at load | refuse to start (`ArtifactError`) |
| garbage scores (NaN) | treated as reranker failure for that request |
| offline summary cache damaged or index unreadable | regenerate the summaries (the index is only a lookup table) |
| two runs share one artifact root | both artifacts are valid; one index entry may be lost and regenerated later. The cache key holds the model name, not its revision, so a moved model reference reuses old summaries: run one writer per root and pin model revisions to compare |

Every stage has a timeout from config (`SIFT_ENCODE_TIMEOUT_MS`, `SIFT_ANN_TIMEOUT_MS`,
`SIFT_BM25_TIMEOUT_MS`, `SIFT_RERANK_TIMEOUT_MS`). A timeout ends the request's wait, but an
encode, ANN or BM25 call already running in a worker thread finishes its work, because Python
threads cannot be cancelled. The worker pool size bounds that leftover work. A rerank request
whose caller gave up while it was still queued is dropped before it reaches the model. There
are no network calls inside the online path except the HTTP request itself, so retries do not
apply there.

Two limits are deliberately left to the platform rather than the application. First, the API
caps each request body (2 MiB, and 256 documents of at most 4,096 characters for `/rerank`) but
does not cap how many bodies are parsed at once; concurrency is bounded by the server's
connection limit and the pod's CPU and memory limits, and an ingress or service mesh should
enforce per-client rate limits in front of it. Second, optional hybrid BM25 calls and BM25
fallback calls (dense failed) share one lexical worker pool. Under a hybrid-heavy load a
fallback can therefore wait behind hybrid work and hit its own deadline, which returns 503 rather
than a slow answer. We accept that: a second pool would only move the contention, and the BM25
deadline keeps the wait bounded. Splitting the pools is the change to make if the load test shows
fallback 503s while dense is down.

## 6. Capacity estimates

| Quantity | Estimate |
|---|---|
| catalogue | 482,105 items × ~600 chars text ≈ 0.3 GB text |
| embeddings (384-d fp32) | 482,105 × 384 × 4 B = **741 MB** |
| FAISS flat | 741 MB |
| HNSW (M=32) | 741 MB vectors + ~482k × 64 links × 4 B ≈ 123 MB graph → **~0.86 GB** |
| IVF-PQ (nlist=2048, m=48, 8 bits) | 482k × 48 B = 23 MB codes + 4 MB ids + 3 MB centroids → **~30 MB** |
| BM25 (bm25s sparse) | ~ 482k docs × ~80 unique terms × 8 B ≈ 0.3 GB |
| offline embedding (T4, bge-small, *estimate*) | ~1–2k items/s → 4–8 min per catalogue |
| training (T4, 20k queries, 1 epoch) | ~10 min per strategy (*estimate*) |
| rerank load at 10 RPS × 50 items | 500 pairs/s; MiniLM-L6 on T4 should exceed this |

Disk: raw parquet 1.16 GB; derived artifacts ~3 GB per run on the Kaggle VM; only manifests and
results are committed.

## 7. Compute and environments (ADR-0002)

- Laptop: development, unit tests, small smoke runs only. No sustained benchmark or training load.
- Kaggle notebook VM (NVIDIA T4 16 GB, 4 vCPU): all training, embedding, index sweeps and
  benchmarks, pushed by `deploy/kaggle/push.py` from a committed tree. CPU and GPU results are
  reported separately, each with a hardware manifest.

## 8. Out of scope

Personalisation, online learning, distributed indexes, user accounts, a UI beyond a minimal demo
page, multilingual ESCI locales, training the rerankers (they are used zero-shot; only the
retriever is fine-tuned).
