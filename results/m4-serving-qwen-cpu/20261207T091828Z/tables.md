# m4-serving-qwen-cpu (20261207T091828Z)

Requests: 40, pairs: 804, cost basis: assumption: GCP us-central1 on-demand list price of n1-standard-4 (4 vCPU) $0.19/h

## Throughput and quality

| config | text | pairs/s median [min–max] | vs first | $ / 1M pairs | closed-loop p50/p95/p99 ms | median per-rep max GC pause ms | NDCG@10 | Δ vs first [95% CI] |
|---|---|---|---|---|---|---|---|---|
| naive | full | 0.360 [0.359–0.363] | 1.00× | 146.794 | 201776.6 / 353904.6 / 364490.7 | 0.9 | 0.7290 | — |
| +batched+single-forward | full | 0.290 [0.284–0.292] | 0.81× | 182.090 | 247539.2 / 417798.5 / 421241.4 | 0.0 | 0.7290 | +0.0000 [+0.0000, +0.0000] |
| +prefix-kv | full | 0.371 [0.370–0.374] | 1.03× | 142.221 | 195799.8 / 324550.2 / 326376.7 | 0.0 | 0.7290 | +0.0000 [+0.0000, +0.0000] |

## NDCG@10: all pairs

3 pairs in the Holm family; pairs with identical per-query scores omitted.

| B vs A | B − A | 95% CI | p | p (Holm) |
|---|---|---|---|---|

`*` Holm-adjusted p < 0.05 (paired randomisation test).
