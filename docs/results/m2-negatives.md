# M2 results: negative-sampling ablation for the two-tower retriever

Raw data and generated tables: [`results/m2-negatives/20261208T084514Z/`](../../results/m2-negatives/20261208T084514Z/)
([retrieval tables](../../results/m2-negatives/20261208T084514Z/tables.md),
[training tables](../../results/m2-negatives/20261208T084514Z/training.md)). Regenerate with
`make reproduce`. `rankings.parquet` (214 MB) is not committed; its sha256 is in
`rankings.parquet.sha256`.

## Setup

- **Hardware**: Kaggle, Tesla T4 (16 GB), `Intel(R) Xeon(R) CPU @ 2.00GHz`, 4 vCPU, 31.3 GB RAM.
  Full manifest in `manifest.json`.
- **Software**: torch 2.15.0+cu132, sentence-transformers 6.3.0, bm25s 0.3.17, faiss-cpu 1.16.1.
- **Commit**: `448ed5b`, seed 1234 (training seeds 1, 2, 3), dataset digest `f26a1cf5722d2cf0`.
  Command: `sift train experiments/m2-negatives.yaml --dataset f26a1cf5722d2cf0`.
- **Model**: `BAAI/bge-small-en-v1.5` fine-tuned for one epoch on a fixed 8,000-query subset
  (69,180 training examples), batch 128 (cached mini-batches of 32), lr 2e-5, fp16, 128-token
  inputs. This is the ADR-0004 amended budget: strategies are compared under it, not at
  convergence.
- **Strategies** (ADR-0004): (a) random catalogue items, (b) in-batch only, (c) BM25 top-30
  hard negatives, (d) ESCI Irrelevant labels, (e) BM25 hard negatives filtered by the MiniLM
  cross-encoder (drop candidates scoring at or above the median score of dev Exact pairs). When a strategy has no
  candidate for a query it falls back to a random negative.
- **Evaluation**: exact search over the 482,105-item catalogue, same harness and queries as M1
  (dev 1,000, test 8,956). Seed 1 of each strategy is also reranked to depth 100 by
  `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Statistics**: strategy rows compare per-query scores averaged over the three seeds; paired
  randomisation test, 10,000 resamples, Holm correction over the 78 pairs per metric and
  split; bootstrap 95% CIs (ADR-0003).

## What we found (test split, 8,956 queries)

Across-seed mean ± std:

| strategy | NDCG@10 | MRR@10 | Recall@100 | fallback rate | train s (median) |
|---|---|---|---|---|---|
| BM25 (M1 baseline) | 0.3194 | 0.4622 | 0.5815 | — | — |
| zero-shot bge-small | 0.3361 | 0.4942 | 0.6127 | — | — |
| (a) random | 0.3425 ± 0.0009 | 0.4981 ± 0.0016 | 0.6300 ± 0.0004 | n/a | 1136 |
| (b) in-batch | 0.3414 ± 0.0008 | 0.4956 ± 0.0008 | 0.6285 ± 0.0003 | n/a | 690 |
| (c) BM25-hard | 0.3324 ± 0.0017 | 0.4837 ± 0.0020 | 0.6169 ± 0.0013 | 0.014 | 1151 |
| (d) ESCI-irrelevant | **0.3458 ± 0.0006** | **0.5028 ± 0.0006** | **0.6317 ± 0.0009** | 0.422 | 1148 |
| (e) BM25-hard filtered | 0.3406 ± 0.0010 | 0.4949 ± 0.0014 | 0.6261 ± 0.0012 | 0.122 | 1147 |

NDCG@10 differences (B − A, 95% CI, `*` = Holm p < 0.05):

| B vs A | Δ NDCG@10 | Δ Recall@100 |
|---|---|---|
| ESCI-irrelevant vs zero-shot | +0.0097 [+0.0063, +0.0131]\* | +0.0191 [+0.0148, +0.0233]\* |
| random vs zero-shot | +0.0064 [+0.0031, +0.0098]\* | +0.0173 [+0.0131, +0.0215]\* |
| in-batch vs zero-shot | +0.0052 [+0.0020, +0.0086]\* | +0.0159 [+0.0117, +0.0199]\* |
| BM25-hard filtered vs zero-shot | +0.0044 [+0.0010, +0.0080] | +0.0134 [+0.0092, +0.0174]\* |
| BM25-hard vs zero-shot | −0.0037 [−0.0073, −0.0001] | +0.0043 [−0.0000, +0.0085] |
| ESCI-irrelevant vs random | +0.0033 [+0.0024, +0.0041]\* | +0.0018 [+0.0005, +0.0029] |
| BM25-hard vs random | −0.0101 [−0.0124, −0.0080]\* | −0.0130 [−0.0156, −0.0104]\* |
| BM25-hard filtered vs BM25-hard | +0.0081 [+0.0072, +0.0091]\* | +0.0091 [+0.0079, +0.0104]\* |

- **Labelled negatives win, by a small margin.** ESCI Irrelevant negatives give the best
  first stage on NDCG@10, MRR@10 and Recall@100 (random edges it on Recall@500, 0.7958 vs
  0.7948): +0.0097 NDCG@10 over zero-shot and +0.0033 over random
  negatives, both significant. 42% of its training examples use a random-negative fallback
  (no Irrelevant label for the query), so it is partly a random/labelled mix.
- **Unfiltered BM25 hard negatives hurt** (negative result). They are the worst fine-tuned
  strategy, significantly below random (−0.0101 NDCG@10) and not better than the zero-shot model
  it started from. Filtering them with the cross-encoder recovers +0.0081, consistent with
  BM25's top 30 containing unlabelled relevant products (false negatives). Even filtered, they
  do not beat random negatives (−0.0020 [−0.0038, −0.0001], Holm p = 0.33).
- **In-batch only is nearly as good as random and 39% cheaper to train** (690 s vs 1,136 s
  median), because it skips the explicit negative column. Its −0.0012 NDCG@10 gap to random is
  statistically significant but small.
- **Fine-tuning helps the first stage more than the final ranking.** All five strategies beat
  BM25 by +0.013 to +0.026 NDCG@10 and the zero-shot model on Recall@100 by up to +0.019.
- **After reranking the strategies almost converge.** With seed 1 reranked, test NDCG@10 spans
  0.3947–0.3976 and none differs significantly from zero-shot + rerank (0.3971). The two that
  rank highest after reranking are the BM25-mined ones (filtered 0.3976, unfiltered 0.3969),
  the opposite of their first-stage order; the largest gap, filtered vs random, is +0.0029
  [+0.0017, +0.0042]\*. A better first stage mainly buys Recall@100, which bounds what the
  reranker can recover, not a better final top 10 on this data.
- Dev (1,000 queries) gives the same first-stage order. With fewer queries, only the gaps
  involving unfiltered BM25-hard and ESCI-irrelevant vs in-batch survive Holm there; no strategy
  differs significantly from zero-shot on dev.

## Limitations

- One epoch on 8,000 of the training queries (ADR-0004 amendment); longer training could change
  the gaps, especially for hard negatives, which often need more steps.
- Rerank comparisons use one seed per strategy.
- The filter uses the same MiniLM cross-encoder that later reranks, so the filtered strategy and
  the reranker share a teacher.
- Numbers come from one Kaggle T4 session; training times depend on the shared host.
