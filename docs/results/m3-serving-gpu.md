# M3 results: reranker serving engine on a T4 (MiniLM cross-encoder, Qwen3 reranker)

Raw data and generated tables:

- MiniLM-L6 cross-encoder: [`results/m3-serving-minilm-gpu/20261207T185542Z/`](../../results/m3-serving-minilm-gpu/20261207T185542Z/)
  ([tables](../../results/m3-serving-minilm-gpu/20261207T185542Z/tables.md))
- Qwen3-Reranker-0.6B: [`results/m3-serving-qwen-gpu/20261207T204619Z/`](../../results/m3-serving-qwen-gpu/20261207T204619Z/)
  ([tables](../../results/m3-serving-qwen-gpu/20261207T204619Z/tables.md))

Regenerate with `make reproduce`.

## Setup

- **Hardware**: Kaggle, one Tesla T4 (16 GB) in use, `Intel(R) Xeon(R) CPU @ 2.00GHz`, 4 vCPU,
  31.3 GB RAM. Full manifest in each `manifest.json`.
- **Software**: torch 2.15.0+cu132, transformers 5.26.0, sentence-transformers 6.3.0.
- **Commit**: `80a405d`, seed 1234, dataset digest `f26a1cf5722d2cf0`.
- **Workload**: ESCI dev judged pools (a mean of ~20 pairs per request), 16 concurrent clients
  closed-loop, 3 repetitions after warm-up. MiniLM: 1,000 requests, 19,994 pairs, fp32 unless
  stated. Qwen: 300 requests, 6,231 pairs, fp16.
- **Open-loop latency**: Poisson arrivals for 30 s at two points: 80% of the naive config's
  closed-loop request rate, and 50% of the best config's.
- **Quality**: paired NDCG@10 against `naive` (bootstrap CI, randomisation test; ADR-0003).
- **Cost**: $/1M pairs converts throughput at an assumed $0.54/h (GCP T4 + n1-standard-4 list
  price). It is not a measured bill.

## What we found: MiniLM-L6

| config | pairs/s median [min–max] | vs naive | NDCG@10 Δ [95% CI] |
|---|---|---|---|
| naive | 186 [184–191] | 1.00× | — |
| +batched-forward | 343 [342–344] | 1.85× | +0.0000 [+0.0000, +0.0000] |
| +batch-tokenize | 348 [346–348] | 1.87× | +0.0000 [+0.0000, +0.0000] |
| +micro-batch | 320 [320–322] | 1.73× | +0.0000 [+0.0000, +0.0000] |
| +length-buckets | 368 [368–369] | 1.98× | +0.0000 [+0.0000, +0.0000] |
| +gc-freeze | 369 [367–370] | 1.99× | +0.0000 [+0.0000, +0.0000] |
| full+fp16 | 774 [770–782] | 4.17× | −0.0003 [−0.0006, −0.0001] |

- **Batching the forward pass is the big step (1.85×).** Batched tokenisation adds little on
  top (1.87×): with ~20 short pairs per request, tokenising is not the bottleneck here.
- **Micro-batching across requests hurts on its own** (1.73×, and `only-micro-batch` 1.69×).
  Merged batches mix long and short items, so padding grows. **Length buckets recover it**
  (1.98×): removing buckets from the full stack drops it to 1.72×.
- **`gc.freeze` has no measurable effect.** The median per-repetition max GC pause is at most
  1.0 ms in every row, so the 100–300 ms stalls reported by LinkedIn do not occur in this
  process. This is a null result for our workload, not a contradiction of theirs.
- **fp16 is the largest single win.** Switching the full stack from fp32 to fp16 takes it
  from 369 to 774 pairs/s (2.10×); against naive that is 4.17×. The NDCG@10 change is −0.0003
  with a 95% CI of [−0.0006, −0.0001], well inside the 0.005 tolerance. Its unadjusted
  randomisation p is 0.017 (`quality.csv`). Under ADR-0003 the family is all 78 pairs of the
  13 configs. The 12 fp32 configs return identical scores, so the 12 fp16-vs-fp32 pairs share
  that p and are the smallest in the family; Holm gives min(1, 78 × 0.017) = 1. Not a
  significant change.
- **Latency under load.** At 19.4 req/s (50% of the best config's rate) the naive engine is
  over capacity: its p99 is 34,426 ms because the queue grows for the whole window. The full
  stack with fp16 holds p99 at 446 ms. At 7.4 req/s (80% of naive), p99 falls from 1,609 ms
  (naive) to 186 ms (full+fp16).

## What we found: Qwen3-Reranker-0.6B (fp16)

| config | pairs/s median [min–max] | vs naive | NDCG@10 Δ [95% CI] |
|---|---|---|---|
| naive | 22.6 [22.6–22.7] | 1.00× | — |
| +batched-forward | 29.2 [29.1–29.2] | 1.29× | −0.0003 [−0.0011, +0.0004] |
| +single-forward | 29.4 [29.3–29.4] | 1.30× | +0.0002 [−0.0005, +0.0009] |
| +length-buckets | 33.8 [33.8–33.9] | 1.49× | +0.0003 [−0.0002, +0.0010] |
| +prefix-kv | 34.1 [34.1–34.2] | 1.51× | −0.0004 [−0.0016, +0.0005] |
| only-prefix-kv | 33.8 [33.8–33.9] | 1.49× | −0.0004 [−0.0016, +0.0005] |
| full-minus-micro-batch | 34.2 [34.1–34.2] | 1.51× | −0.0004 [−0.0016, +0.0005] |

- **The LLM reranker gains less from batching (1.29×) than MiniLM**: at 0.6B parameters each
  forward pass is already large enough to use most of the T4.
- **Skipping the decode loop (single forward) adds almost nothing here (1.29× → 1.30×).** The
  baseline calls `generate` for one new token, so there is no decode loop to remove; single
  forward only drops `generate`'s overhead and the full-vocabulary output head.
- **Shared-prefix KV reuse helps on its own**: `only-prefix-kv` (on top of single-forward)
  reaches 33.8 pairs/s, 1.15× over `+single-forward`. On top of micro-batching and length
  buckets it adds only 1% (33.7 → 34.1), so the two overlap in what they save.
- **Micro-batching costs tail latency here.** At 0.8 req/s, `full-minus-micro-batch` has p99
  2,148 ms against 2,426 ms for the full stack and 3,879 ms for naive. The lowest p99 at that
  point is `only-prefix-kv`, 2,116 ms.
- Every NDCG@10 CI against naive includes 0.
- The two models ran on different request sets (300 vs 1,000 queries), so their NDCG@10
  values (0.7449 and 0.7399) are not comparable and we draw no quality conclusion between
  them. On throughput, Qwen's best config (34.2 pairs/s, `full-minus-micro-batch`) is about
  1/23 of MiniLM's best (774 pairs/s, `full+fp16`).

## Limitations

- One GPU type (T4), one run per config with 3 repetitions. Kaggle's T4 shares a host with
  other tenants; the min–max spreads are small, but we cannot rule out noisy neighbours.
- Open-loop windows are 30 s; at 0.8 req/s each Qwen repetition completes only 19–27
  requests, so its p99 is close to the maximum and should be read as indicative.
- The engine is the M3 code at `80a405d`. Per-optimisation ratios are relative to our naive
  baseline, not to LinkedIn's engine.
