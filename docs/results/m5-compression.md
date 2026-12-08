# M5 results: context compression vs model compression

Raw data, generated tables and Pareto plot:
[`results/m5-compression-gpu/20261208T082257Z/`](../../results/m5-compression-gpu/20261208T082257Z/)
([tables](../../results/m5-compression-gpu/20261208T082257Z/tables.md)). Regenerate with
`make reproduce`.

![NDCG@10 vs cost per 1M pairs](../../results/m5-compression-gpu/20261208T082257Z/pareto.png)

## Setup

- **Hardware**: Kaggle, one Tesla T4 (16 GB) in use, `Intel(R) Xeon(R) CPU @ 2.00GHz`, 4 vCPU.
  Full manifest in `manifest.json`.
- **Commit**: `448ed5b` (tag `run/448ed5b`), seed 1234, dataset digest `f26a1cf5722d2cf0`.
- **Workload**: ESCI **test** judged pools, 1,000 requests, 20,054 (query, item) pairs; 16
  concurrent clients closed-loop, 3 repetitions after warm-up. Every config scores the same
  requests, so all quality comparisons are paired.
- **Serving stack**: the full M3 engine (batched forward and tokenisation, micro-batching with
  length buckets, `gc.freeze`) for every MiniLM row; the Qwen rows add the single-forward path.
- **Context compression** (item text shown to `cross-encoder/ms-marco-MiniLM-L-6-v2`, fp16):
  title only; first 48 whitespace-separated words (`truncate48`; shorter items stay whole); an extractive summary; an LLM summary from
  `Qwen/Qwen2.5-0.5B-Instruct`, computed offline.
- **Model compression** (full item text): MiniLM L6 in fp32, MiniLM L2 and L12 in fp16, and
  Qwen3-Reranker-0.6B in fp16 (with full text and with titles).
- **Statistics**: paired NDCG@10 differences with bootstrap 95% CIs; randomisation-test p,
  Holm-adjusted over all 45 pairs (ADR-0003). `*` = Holm p < 0.05.
- **Cost** converts throughput at an assumed $0.54/h (GCP T4 + n1-standard-4 list price).

## What we found

| config | words / item | pairs/s median [min–max] | vs L6-full | NDCG@10 | Δ vs L6-full [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|
| L6-full (reference) | 179.4 | 838 [837–841] | 1.00× | 0.7437 | — | — |
| L6-title | 16.2 | 4088 [4062–4152] | 4.88× | 0.7272 | −0.0165 [−0.0234, −0.0095] * | 0.0045 |
| L6-truncate48 | 42.2 | 2325 [2282–2338] | 2.77× | 0.7391 | −0.0046 [−0.0097, +0.0006] | 0.9195 |
| L6-extractive | 45.8 | 2188 [2152–2192] | 2.61× | 0.7368 | −0.0069 [−0.0121, −0.0018] | 0.1512 |
| L6-llm-summary | 28.0 | 3116 [3111–3122] | 3.72× | 0.7271 | −0.0166 [−0.0246, −0.0088] * | 0.0060 |
| L6-fp32 | 179.4 | 407 [401–411] | 0.49× | 0.7443 | +0.0006 [+0.0001, +0.0013] | 0.5249 |
| L2-fp16 | 179.4 | 1012 [1012–1013] | 1.21× | 0.7284 | −0.0153 [−0.0214, −0.0093] * | 0.0045 |
| L12-fp16 | 179.4 | 681 [666–681] | 0.81× | 0.7455 | +0.0018 [−0.0025, +0.0062] | 1.0000 |
| qwen3-0.6b-fp16 | 179.4 | 37.4 [37.4–37.4] | 0.04× | 0.7621 | +0.0184 [+0.0099, +0.0269] * | 0.0060 |
| qwen3-0.6b-fp16-title | 16.2 | 140 [140–141] | 0.17× | 0.7469 | +0.0032 [−0.0060, +0.0124] | 1.0000 |

All values are copied from `tables.md`; the 45-pair table is there too.

- **Context compression beats model compression at the same speed-up.** Truncating items to 48
  words gives 2.77× throughput with no significant NDCG@10 loss (−0.0046, Holm p = 0.92,
  inside the 0.005 tolerance). Shrinking the model to MiniLM-L2 gives only 1.21× and loses
  0.0153 NDCG@10 (significant). Truncation vs L2: +0.0106 NDCG@10 [+0.0036, +0.0177] in
  truncation's favour (unadjusted p = 0.0035, Holm p = 0.0735, so not significant after
  correcting for 45 pairs) at 2.3× L2's throughput. This is the same direction as LinkedIn's
  finding, at our scale.
- **The LLM summary is the wrong trade here.** It is shorter than truncation (28 vs 42 words)
  and 3.72× faster than full text, but it loses as much quality as titles alone (−0.0166,
  significant; vs truncate48: −0.0119, Holm p = 0.042) and costs 970 s of offline GPU time for
  this pool. The likely reason is that a 0.5B instruction model's summaries drop details the
  reranker uses (we have not inspected them systematically). LinkedIn
  trained their summariser with RL against the ranker; ours is zero-shot, so this is a result
  about untrained summaries, not about summarisation in general.
- **Titles alone are the fastest (4.88×) and lose 0.0165 NDCG@10**, well outside the 0.005
  tolerance.
- **fp16 is free quality-wise**: L6 fp32 → fp16 doubles throughput (407 → 838 pairs/s) and the
  NDCG@10 change is not significant (Holm p = 0.52).
- **A bigger model buys quality, at a large cost.** Qwen3-0.6B is the only config significantly
  *better* than L6-full (+0.0184) but runs at 0.04× its throughput (about 22× the cost per
  pair). Giving Qwen only titles keeps 3.7× of its speed back and lands at L6-full's quality
  (+0.0032, not significant). MiniLM-L12 is slower than L6 (0.81×) with no significant gain.
- **The measured Pareto front** (no other config is both cheaper and better) is, from cheap to
  expensive: L6-title, L6-truncate48, L6-full, L12-fp16, qwen3-0.6b-fp16-title, qwen3-0.6b-fp16.
  Extractive and LLM summaries, L2 and L6-fp32 are dominated: truncate48 is cheaper and better
  than extractive, title than the LLM summary, truncate48 than L2, and L12 than L6-fp32. Many
  adjacent front points do not differ significantly in quality (see the all-pairs table).

## Limitations

- One GPU type (T4), one run per config with 3 repetitions; the cost axis is an assumed list
  price converted from measured throughput.
- Quality is NDCG@10 of the reranked judged pool (ESCI Task 1 style), not of full-catalogue
  retrieval.
- Truncation length (48 words) and the summariser prompt were fixed in advance, not tuned.
- The LLM summaries were generated once and cached; their 970 s cost is for this pool's items
  only and would scale with the catalogue.
