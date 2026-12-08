# m6-e2e-gpu (20261208T092139Z)

Offline index build: 482105 items, embed 831 s, index 240 s.

## Client-side latency (open loop, from scheduled arrival)

Latency percentiles cover HTTP 200 responses only and are computed per repetition; p50/p95/p99 show the median over repetitions and p99 [min–max] its range. sent, errors and degraded are totals over all repetitions.

| offered req/s | sent | errors | degraded | p50 ms | p95 ms | p99 ms | p99 [min–max] |
|---|---|---|---|---|---|---|---|
| 10.0 | 1840 | 0 | 236 | 245.4 | 539.8 | 568.9 | 568.9 [567.9–580.3] |
| 25.0 | 4515 | 0 | 4400 | 545.5 | 640.4 | 738.5 | 738.5 [737.0–888.5] |
| 50.0 | 8991 | 2 | 8983 | 1137.4 | 1370.1 | 1655.4 | 1655.4 [1547.4–1730.4] |
| 100.0 | 18065 | 7818 | 9366 | 51476.5 | 122229.5 | 138488.5 | 138488.5 [135594.5–146137.7] |

## Server-side stage timings

| offered req/s | encode p50/p99 ms | ann p50/p99 ms | bm25 p50/p99 ms | fusion p50/p99 ms | rerank p50/p99 ms | total p50/p99 ms |
|---|---|---|---|---|---|---|
| 10.0 | 17.64 / 76.76 | 1.23 / 7.30 | — / — | — / — | 217.62 / 503.23 | 240.40 / 559.57 |
| 25.0 | 37.82 / 172.48 | 1.35 / 96.43 | — / — | — / — | 500.25 / 510.22 | 540.22 / 731.30 |
| 50.0 | 502.63 / 536.11 | 471.31 / 525.72 | 86.84 / 296.00 | 0.64 / 4.63 | 502.60 / 534.45 | 1101.07 / 1611.05 |
| 100.0 | 188.96 / 557.11 | 2.85 / 523.51 | 282.16 / 497.08 | 0.65 / 9.94 | 500.58 / 585.14 | 896.23 / 1662.81 |
