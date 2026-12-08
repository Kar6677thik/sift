# M6 results: end-to-end `/search` under open-loop load

Raw data and generated tables: [`results/m6-e2e-gpu/20261208T092139Z/`](../../results/m6-e2e-gpu/20261208T092139Z/)
([tables](../../results/m6-e2e-gpu/20261208T092139Z/tables.md)); every request is in
`requests.parquet`. Regenerate with `make reproduce`.

## Setup

- **Hardware**: Kaggle, one Tesla T4, `Intel(R) Xeon(R) CPU @ 2.00GHz`, 4 vCPU. The server and the
  load generator share the VM.
- **Commit**: `448ed5b` (tag `run/448ed5b`), seed 1234, dataset digest `f26a1cf5722d2cf0`.
- **Stack**: one `sift serve` process. bge-small query tower (GPU); HNSW (M=32, efSearch 128)
  over all 482,105 items, 200 candidates; MiniLM-L6 cross-encoder in fp16 with the full M3
  engine, reranking the top 50 with a 500 ms deadline; `hybrid=false` (BM25 only as fallback).
  Encode, ANN and BM25 deadlines are 500 ms each (design §5).
- **Load**: 2,000 test queries, Poisson arrivals at 10, 25, 50 and 100 req/s, 60 s per
  repetition, 3 repetitions. Latency is measured by the client from each request's scheduled
  arrival, so queueing anywhere counts.
- **Offline**: embedding the catalogue took 831 s and building HNSW 240 s.

## What we found

| offered req/s | sent | non-200 | degraded responses | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|---|
| 10 | 1,840 | 0 | 236 (12.8%) | 245.4 | 539.8 | 568.9 |
| 25 | 4,515 | 0 | 4,400 (97.5%) | 545.5 | 640.4 | 738.5 |
| 50 | 8,991 | 2 | 8,983 (99.9%) | 1,137.4 | 1,370.1 | 1,655.4 |
| 100 | 18,065 | 7,818 | 9,366 | 51,476.5 | 122,229.5 | 138,488.5 |

From `tables.md` and `requests.parquet`. "Degraded" means a 200 response that skipped a stage.
Latency percentiles are over HTTP 200 responses only, computed per 60 s repetition, and the median of the 3 repetitions is reported; sent, errors and degraded are totals over the repetitions. At 100 req/s they therefore exclude the 7,818 non-200 requests and describe only the
requests that got an answer.

- **The reranker sets the capacity.** Each request reranks 50 pairs, and this engine scores
  about 774–838 pairs/s on the T4 (M3, M5), so it saturates near 15–17 req/s. At 10 req/s the
  service answers fully reranked results for 87% of requests, with p99 569 ms; the rest hit the
  500 ms rerank deadline and return first-stage order. At 25 req/s the reranker is over
  capacity and 97.5% of responses fall back to first-stage order. The deadline holds the
  latency: p99 is 739 ms rather than growing without bound.
- **At 50 req/s the dense stages degrade too.** Query encoding (p50 503 ms) and ANN (p50 471 ms)
  hit their deadlines, and 8,628 of 8,991 responses are BM25 fallback without rerank. The
  query tower and the reranker share one GPU and one process, so encode work queues behind
  rerank batches. Every request still got an answer (2 client read errors).
- **At 100 req/s the single process collapses.** 7,808 requests return 503 (no first stage
  answered in time) and 10 fail at the HTTP layer; latency from scheduled arrival reaches a p50
  of 51 s because requests queue before the application sees them. Deadlines bound the time
  inside each stage, but there is no admission control in front of them, so the queue at the
  door grows.
- **Graceful degradation works as designed up to about 3× capacity**, and the per-stage
  timings show where the time goes: at 10 req/s encode p50 is 17.6 ms, ANN 1.2 ms and rerank
  217.6 ms of a 240.4 ms server total.

## What this implies

- Serving more than ~15 req/s with reranking needs more reranker throughput per replica (a
  shorter rerank depth, truncated item text from M5, or a second GPU) or more replicas; the
  manifests already run the service as a horizontally scaled Deployment.
- An admission limit (shed with 503 + `Retry-After` once in-flight requests exceed what the
  deadlines can serve) would turn the 100 req/s collapse into fast rejections. It is listed on
  the roadmap.

## Limitations

- One process on one shared VM, with the load generator on the same 4 vCPU; client-side CPU
  contention is part of the measured latency at high load.
- 60 s windows, 3 repetitions per rate; four rates only, so the exact knee between 10 and
  25 req/s is not located.
- The rerank depth (50) and deadlines (500 ms) were fixed in advance, not tuned for capacity.
