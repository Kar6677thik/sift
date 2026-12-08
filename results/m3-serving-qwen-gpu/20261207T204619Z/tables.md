# m3-serving-qwen-gpu (20261207T204619Z)

Requests: 300, pairs: 6231, cost basis: assumption: GCP us-central1 on-demand list price, NVIDIA T4 $0.35/h + n1-standard-4 $0.19/h; Kaggle itself is free

## Throughput and quality

| config | text | pairs/s median [min–max] | vs first | $ / 1M pairs | closed-loop p50/p95/p99 ms | median per-rep max GC pause ms | NDCG@10 | Δ vs first [95% CI] |
|---|---|---|---|---|---|---|---|---|
| naive | full | 22.6 [22.6–22.7] | 1.00× | 6.627 | 14510.9 / 17722.4 / 18552.9 | 0.7 | 0.7449 | — |
| +batched-forward | full | 29.2 [29.1–29.2] | 1.29× | 5.141 | 11205.8 / 13865.9 / 14409.8 | 0.4 | 0.7445 | -0.0003 [-0.0011, +0.0004] |
| +batch-tokenize | full | 29.1 [29.1–29.2] | 1.29× | 5.146 | 11214.6 / 13837.4 / 14374.6 | 0.5 | 0.7445 | -0.0003 [-0.0011, +0.0004] |
| +single-forward | full | 29.4 [29.3–29.4] | 1.30× | 5.108 | 11145.0 / 13740.8 / 14274.1 | 0.4 | 0.7450 | +0.0002 [-0.0005, +0.0009] |
| +micro-batch | full | 28.7 [28.7–28.8] | 1.27× | 5.227 | 12197.2 / 16177.3 / 16874.9 | 0.9 | 0.7454 | +0.0005 [-0.0001, +0.0014] |
| +length-buckets | full | 33.8 [33.8–33.9] | 1.49× | 4.436 | 10235.1 / 14124.0 / 15023.8 | 0.7 | 0.7452 | +0.0003 [-0.0002, +0.0010] |
| +gc-freeze | full | 33.7 [33.7–33.8] | 1.49× | 4.449 | 10266.7 / 14145.2 / 15043.6 | 0.9 | 0.7452 | +0.0003 [-0.0002, +0.0010] |
| +prefix-kv | full | 34.1 [34.1–34.2] | 1.51× | 4.393 | 10091.4 / 13420.8 / 14076.0 | 0.4 | 0.7444 | -0.0004 [-0.0016, +0.0005] |
| only-micro-batch | full | 28.7 [28.7–28.8] | 1.27× | 5.219 | 12182.0 / 16140.8 / 16857.6 | 0.9 | 0.7454 | +0.0005 [-0.0001, +0.0014] |
| only-length-buckets | full | 29.8 [29.8–29.9] | 1.32× | 5.030 | 10890.9 / 13498.0 / 14027.8 | 0.4 | 0.7450 | +0.0002 [-0.0005, +0.0009] |
| only-gc-freeze | full | 29.4 [29.3–29.4] | 1.30× | 5.108 | 11135.1 / 13767.8 / 14299.4 | 0.4 | 0.7450 | +0.0002 [-0.0005, +0.0009] |
| only-prefix-kv | full | 33.8 [33.8–33.9] | 1.49× | 4.438 | 9733.2 / 11645.8 / 12090.5 | 0.6 | 0.7445 | -0.0004 [-0.0016, +0.0005] |
| full-minus-single-forward-and-prefix-kv | full | 33.7 [33.6–33.7] | 1.49× | 4.455 | 10282.0 / 14182.3 / 15097.4 | 0.9 | 0.7444 | -0.0004 [-0.0012, +0.0003] |
| full-minus-micro-batch | full | 34.2 [34.1–34.2] | 1.51× | 4.390 | 9475.7 / 11591.4 / 11946.7 | 0.6 | 0.7444 | -0.0004 [-0.0016, +0.0005] |

## NDCG@10: all pairs

91 pairs in the Holm family; pairs with identical per-query scores omitted.

| B vs A | B − A | 95% CI | p | p (Holm) |
|---|---|---|---|---|
| +batched-forward vs naive | -0.0003 | [-0.0011, +0.0004] | 0.3818 | 1.0000 |
| +batch-tokenize vs naive | -0.0003 | [-0.0011, +0.0004] | 0.3818 | 1.0000 |
| +single-forward vs naive | +0.0002 | [-0.0005, +0.0009] | 0.6895 | 1.0000 |
| +micro-batch vs naive | +0.0005 | [-0.0001, +0.0014] | 0.1788 | 1.0000 |
| +length-buckets vs naive | +0.0003 | [-0.0002, +0.0010] | 0.3412 | 1.0000 |
| +gc-freeze vs naive | +0.0003 | [-0.0002, +0.0010] | 0.3412 | 1.0000 |
| +prefix-kv vs naive | -0.0004 | [-0.0016, +0.0005] | 0.5210 | 1.0000 |
| only-micro-batch vs naive | +0.0005 | [-0.0001, +0.0014] | 0.1788 | 1.0000 |
| only-length-buckets vs naive | +0.0002 | [-0.0005, +0.0009] | 0.6895 | 1.0000 |
| only-gc-freeze vs naive | +0.0002 | [-0.0005, +0.0009] | 0.6895 | 1.0000 |
| only-prefix-kv vs naive | -0.0004 | [-0.0016, +0.0005] | 0.5579 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs naive | -0.0004 | [-0.0012, +0.0003] | 0.2724 | 1.0000 |
| full-minus-micro-batch vs naive | -0.0004 | [-0.0016, +0.0005] | 0.5210 | 1.0000 |
| +single-forward vs +batched-forward | +0.0005 | [-0.0001, +0.0012] | 0.1465 | 1.0000 |
| +micro-batch vs +batched-forward | +0.0009 | [+0.0001, +0.0018] | 0.0380 | 1.0000 |
| +length-buckets vs +batched-forward | +0.0007 | [+0.0000, +0.0014] | 0.0753 | 1.0000 |
| +gc-freeze vs +batched-forward | +0.0007 | [+0.0000, +0.0014] | 0.0753 | 1.0000 |
| +prefix-kv vs +batched-forward | -0.0001 | [-0.0014, +0.0011] | 0.9103 | 1.0000 |
| only-micro-batch vs +batched-forward | +0.0009 | [+0.0001, +0.0018] | 0.0380 | 1.0000 |
| only-length-buckets vs +batched-forward | +0.0005 | [-0.0001, +0.0012] | 0.1465 | 1.0000 |
| only-gc-freeze vs +batched-forward | +0.0005 | [-0.0001, +0.0012] | 0.1465 | 1.0000 |
| only-prefix-kv vs +batched-forward | -0.0001 | [-0.0014, +0.0011] | 0.9396 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs +batched-forward | -0.0001 | [-0.0007, +0.0005] | 0.8184 | 1.0000 |
| full-minus-micro-batch vs +batched-forward | -0.0001 | [-0.0014, +0.0011] | 0.9103 | 1.0000 |
| +single-forward vs +batch-tokenize | +0.0005 | [-0.0001, +0.0012] | 0.1465 | 1.0000 |
| +micro-batch vs +batch-tokenize | +0.0009 | [+0.0001, +0.0018] | 0.0380 | 1.0000 |
| +length-buckets vs +batch-tokenize | +0.0007 | [+0.0000, +0.0014] | 0.0753 | 1.0000 |
| +gc-freeze vs +batch-tokenize | +0.0007 | [+0.0000, +0.0014] | 0.0753 | 1.0000 |
| +prefix-kv vs +batch-tokenize | -0.0001 | [-0.0014, +0.0011] | 0.9103 | 1.0000 |
| only-micro-batch vs +batch-tokenize | +0.0009 | [+0.0001, +0.0018] | 0.0380 | 1.0000 |
| only-length-buckets vs +batch-tokenize | +0.0005 | [-0.0001, +0.0012] | 0.1465 | 1.0000 |
| only-gc-freeze vs +batch-tokenize | +0.0005 | [-0.0001, +0.0012] | 0.1465 | 1.0000 |
| only-prefix-kv vs +batch-tokenize | -0.0001 | [-0.0014, +0.0011] | 0.9396 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs +batch-tokenize | -0.0001 | [-0.0007, +0.0005] | 0.8184 | 1.0000 |
| full-minus-micro-batch vs +batch-tokenize | -0.0001 | [-0.0014, +0.0011] | 0.9103 | 1.0000 |
| +micro-batch vs +single-forward | +0.0004 | [-0.0002, +0.0011] | 0.3088 | 1.0000 |
| +length-buckets vs +single-forward | +0.0002 | [-0.0003, +0.0007] | 0.5837 | 1.0000 |
| +gc-freeze vs +single-forward | +0.0002 | [-0.0003, +0.0007] | 0.5837 | 1.0000 |
| +prefix-kv vs +single-forward | -0.0006 | [-0.0018, +0.0004] | 0.3673 | 1.0000 |
| only-micro-batch vs +single-forward | +0.0004 | [-0.0002, +0.0011] | 0.3088 | 1.0000 |
| only-prefix-kv vs +single-forward | -0.0005 | [-0.0018, +0.0005] | 0.3934 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs +single-forward | -0.0006 | [-0.0014, +0.0002] | 0.1923 | 1.0000 |
| full-minus-micro-batch vs +single-forward | -0.0006 | [-0.0018, +0.0004] | 0.3673 | 1.0000 |
| +length-buckets vs +micro-batch | -0.0002 | [-0.0008, +0.0001] | 0.5485 | 1.0000 |
| +gc-freeze vs +micro-batch | -0.0002 | [-0.0008, +0.0001] | 0.5485 | 1.0000 |
| +prefix-kv vs +micro-batch | -0.0010 | [-0.0023, +0.0000] | 0.1023 | 1.0000 |
| only-length-buckets vs +micro-batch | -0.0004 | [-0.0011, +0.0002] | 0.3088 | 1.0000 |
| only-gc-freeze vs +micro-batch | -0.0004 | [-0.0011, +0.0002] | 0.3088 | 1.0000 |
| only-prefix-kv vs +micro-batch | -0.0009 | [-0.0022, +0.0000] | 0.1101 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs +micro-batch | -0.0009 | [-0.0019, -0.0002] | 0.0135 | 1.0000 |
| full-minus-micro-batch vs +micro-batch | -0.0010 | [-0.0023, +0.0000] | 0.1023 | 1.0000 |
| +prefix-kv vs +length-buckets | -0.0007 | [-0.0019, +0.0001] | 0.2077 | 1.0000 |
| only-micro-batch vs +length-buckets | +0.0002 | [-0.0001, +0.0008] | 0.5485 | 1.0000 |
| only-length-buckets vs +length-buckets | -0.0002 | [-0.0007, +0.0003] | 0.5837 | 1.0000 |
| only-gc-freeze vs +length-buckets | -0.0002 | [-0.0007, +0.0003] | 0.5837 | 1.0000 |
| only-prefix-kv vs +length-buckets | -0.0007 | [-0.0019, +0.0001] | 0.2243 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs +length-buckets | -0.0007 | [-0.0015, -0.0001] | 0.0130 | 1.0000 |
| full-minus-micro-batch vs +length-buckets | -0.0007 | [-0.0019, +0.0001] | 0.2077 | 1.0000 |
| +prefix-kv vs +gc-freeze | -0.0007 | [-0.0019, +0.0001] | 0.2077 | 1.0000 |
| only-micro-batch vs +gc-freeze | +0.0002 | [-0.0001, +0.0008] | 0.5485 | 1.0000 |
| only-length-buckets vs +gc-freeze | -0.0002 | [-0.0007, +0.0003] | 0.5837 | 1.0000 |
| only-gc-freeze vs +gc-freeze | -0.0002 | [-0.0007, +0.0003] | 0.5837 | 1.0000 |
| only-prefix-kv vs +gc-freeze | -0.0007 | [-0.0019, +0.0001] | 0.2243 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs +gc-freeze | -0.0007 | [-0.0015, -0.0001] | 0.0130 | 1.0000 |
| full-minus-micro-batch vs +gc-freeze | -0.0007 | [-0.0019, +0.0001] | 0.2077 | 1.0000 |
| only-micro-batch vs +prefix-kv | +0.0010 | [-0.0000, +0.0023] | 0.1023 | 1.0000 |
| only-length-buckets vs +prefix-kv | +0.0006 | [-0.0004, +0.0018] | 0.3673 | 1.0000 |
| only-gc-freeze vs +prefix-kv | +0.0006 | [-0.0004, +0.0018] | 0.3673 | 1.0000 |
| only-prefix-kv vs +prefix-kv | +0.0000 | [+0.0000, +0.0001] | 0.5005 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs +prefix-kv | +0.0000 | [-0.0010, +0.0012] | 0.9901 | 1.0000 |
| only-length-buckets vs only-micro-batch | -0.0004 | [-0.0011, +0.0002] | 0.3088 | 1.0000 |
| only-gc-freeze vs only-micro-batch | -0.0004 | [-0.0011, +0.0002] | 0.3088 | 1.0000 |
| only-prefix-kv vs only-micro-batch | -0.0009 | [-0.0022, +0.0000] | 0.1101 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs only-micro-batch | -0.0009 | [-0.0019, -0.0002] | 0.0135 | 1.0000 |
| full-minus-micro-batch vs only-micro-batch | -0.0010 | [-0.0023, +0.0000] | 0.1023 | 1.0000 |
| only-prefix-kv vs only-length-buckets | -0.0005 | [-0.0018, +0.0005] | 0.3934 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs only-length-buckets | -0.0006 | [-0.0014, +0.0002] | 0.1923 | 1.0000 |
| full-minus-micro-batch vs only-length-buckets | -0.0006 | [-0.0018, +0.0004] | 0.3673 | 1.0000 |
| only-prefix-kv vs only-gc-freeze | -0.0005 | [-0.0018, +0.0005] | 0.3934 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs only-gc-freeze | -0.0006 | [-0.0014, +0.0002] | 0.1923 | 1.0000 |
| full-minus-micro-batch vs only-gc-freeze | -0.0006 | [-0.0018, +0.0004] | 0.3673 | 1.0000 |
| full-minus-single-forward-and-prefix-kv vs only-prefix-kv | -0.0000 | [-0.0010, +0.0012] | 0.9842 | 1.0000 |
| full-minus-micro-batch vs only-prefix-kv | -0.0000 | [-0.0001, +0.0000] | 0.5005 | 1.0000 |
| full-minus-micro-batch vs full-minus-single-forward-and-prefix-kv | -0.0000 | [-0.0012, +0.0010] | 0.9901 | 1.0000 |

`*` Holm-adjusted p < 0.05 (paired randomisation test).

## Open-loop latency

| point | config | req/s | p50 ms | p95 ms | p99 ms | p99 [min–max] | completed per rep | rejected (all reps) | GC pause p99 ms |
|---|---|---|---|---|---|---|---|---|---|
| 0.8xnaive | naive | 0.9 | 1690.1 | 3676.0 | 3840.1 | 3840.1 [3757.0–3948.2] | 19–27 | 0 | 0.26 |
| 0.8xnaive | +batched-forward | 0.9 | 769.9 | 2628.3 | 2825.4 | 2825.4 [2719.4–2855.1] | 19–27 | 0 | nan |
| 0.8xnaive | +batch-tokenize | 0.9 | 785.8 | 2645.2 | 2810.0 | 2810.0 [2792.9–2863.9] | 19–27 | 0 | nan |
| 0.8xnaive | +single-forward | 0.9 | 762.6 | 2593.6 | 2781.9 | 2781.9 [2772.2–2792.8] | 19–27 | 0 | nan |
| 0.8xnaive | +micro-batch | 0.9 | 841.2 | 3279.6 | 3434.8 | 3434.8 [3114.3–3506.3] | 19–27 | 0 | nan |
| 0.8xnaive | +length-buckets | 0.9 | 829.4 | 2885.1 | 3066.6 | 3066.6 [2996.2–3145.7] | 19–27 | 0 | nan |
| 0.8xnaive | +gc-freeze | 0.9 | 823.3 | 2858.8 | 3045.4 | 3045.4 [2997.8–3168.0] | 19–27 | 0 | 0.16 |
| 0.8xnaive | +prefix-kv | 0.9 | 672.4 | 2465.9 | 2709.5 | 2709.5 [2479.9–2815.6] | 19–27 | 0 | 0.20 |
| 0.8xnaive | only-micro-batch | 0.9 | 851.6 | 3305.0 | 3460.1 | 3460.1 [3107.8–3568.2] | 19–27 | 0 | 0.39 |
| 0.8xnaive | only-length-buckets | 0.9 | 763.5 | 2584.3 | 2779.0 | 2779.0 [2760.1–2782.2] | 19–27 | 0 | 0.29 |
| 0.8xnaive | only-gc-freeze | 0.9 | 786.9 | 2564.7 | 2782.1 | 2782.1 [2763.1–2818.7] | 19–27 | 0 | 0.13 |
| 0.8xnaive | only-prefix-kv | 0.9 | 663.9 | 2011.5 | 2199.5 | 2199.5 [2102.7–2282.3] | 19–27 | 0 | 0.13 |
| 0.8xnaive | full-minus-single-forward-and-prefix-kv | 0.9 | 839.5 | 2952.5 | 3125.8 | 3125.8 [3049.6–3171.3] | 19–27 | 0 | 0.31 |
| 0.8xnaive | full-minus-micro-batch | 0.9 | 644.7 | 1989.1 | 2189.4 | 2189.4 [2082.6–2254.9] | 19–27 | 0 | 0.20 |
| 0.5xbest | naive | 0.8 | 1759.0 | 3571.3 | 3878.7 | 3878.7 [3752.4–3965.1] | 19–26 | 0 | 0.30 |
| 0.5xbest | +batched-forward | 0.8 | 815.5 | 2564.0 | 2721.8 | 2721.8 [2720.0–2849.6] | 19–26 | 0 | nan |
| 0.5xbest | +batch-tokenize | 0.8 | 811.8 | 2543.8 | 2745.7 | 2745.7 [2711.9–2820.6] | 19–26 | 0 | nan |
| 0.5xbest | +single-forward | 0.8 | 795.4 | 2506.0 | 2681.9 | 2681.9 [2651.2–2771.4] | 19–26 | 0 | nan |
| 0.5xbest | +micro-batch | 0.8 | 795.1 | 3021.7 | 3261.2 | 3261.2 [3037.9–3365.8] | 19–26 | 0 | nan |
| 0.5xbest | +length-buckets | 0.8 | 793.6 | 2767.7 | 3010.0 | 3010.0 [2958.8–3132.2] | 19–26 | 0 | nan |
| 0.5xbest | +gc-freeze | 0.8 | 818.9 | 2760.0 | 3001.5 | 3001.5 [2999.8–3157.0] | 19–26 | 0 | 0.15 |
| 0.5xbest | +prefix-kv | 0.8 | 588.4 | 2160.3 | 2426.4 | 2426.4 [2284.4–2714.5] | 19–26 | 0 | 0.19 |
| 0.5xbest | only-micro-batch | 0.8 | 807.8 | 3016.2 | 3255.2 | 3255.2 [3019.5–3422.2] | 19–26 | 0 | 0.42 |
| 0.5xbest | only-length-buckets | 0.8 | 798.0 | 2528.3 | 2714.5 | 2714.5 [2667.4–2731.8] | 19–26 | 0 | 0.20 |
| 0.5xbest | only-gc-freeze | 0.8 | 793.5 | 2552.6 | 2722.0 | 2722.0 [2696.5–2782.0] | 19–26 | 0 | 0.15 |
| 0.5xbest | only-prefix-kv | 0.8 | 580.4 | 1952.0 | 2115.8 | 2115.8 [1982.0–2233.2] | 19–26 | 0 | 0.20 |
| 0.5xbest | full-minus-single-forward-and-prefix-kv | 0.8 | 821.7 | 2775.6 | 3012.6 | 3012.6 [3006.7–3142.2] | 19–26 | 0 | 0.29 |
| 0.5xbest | full-minus-micro-batch | 0.8 | 587.4 | 1978.8 | 2148.2 | 2148.2 [2011.0–2240.5] | 19–26 | 0 | 0.20 |

## Item text variants

| variant | mean words / item | offline cost s |
|---|---|---|
| full | 187.5 | 0 |
