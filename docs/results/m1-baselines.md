# M1 results: BM25, zero-shot dense, hybrid and cross-encoder rerank

Raw data and generated tables: [`results/m1-baselines/20261207T173822Z/`](../../results/m1-baselines/20261207T173822Z/)
([tables](../../results/m1-baselines/20261207T173822Z/tables.md)). Regenerate with `make reproduce`.

## Setup

- **Hardware**: Kaggle, Tesla T4 (16 GB), `Intel(R) Xeon(R) CPU @ 2.00GHz`, 4 vCPU, 31.3 GB RAM.
  Full manifest in `manifest.json`.
- **Software**: torch 2.15.0+cu132, sentence-transformers 6.3.0, bm25s 0.3.17, faiss-cpu 1.16.1.
- **Commit**: `80a405d` (tag `run/80a405d`), seed 1234, dataset digest `f26a1cf5722d2cf0`.
- **Data**: ESCI English (US locale, `small_version == 1`). The catalogue is every product
  those examples reference: 482,105 items, all of them judged for some query, not the whole
  ESCI product file. Dev: 1,000 queries, test: 8,956 queries.
- **Runs**: BM25 (bm25s); zero-shot `BAAI/bge-small-en-v1.5` (exact search); hybrid = RRF of the
  two; each of those reranked to depth 100 by `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Statistics**: paired randomisation test, 10,000 resamples, Holm correction over the 15
  pairs per metric and split; bootstrap 95% CIs (ADR-0003).

## What we found (test split, 8,956 queries)

| run | NDCG@10 | Recall@100 | Recall@500 | MRR@10 |
|---|---|---|---|---|
| bm25 | 0.3194 | 0.5815 | 0.7389 | 0.4622 |
| zeroshot-bge-small | 0.3361 | 0.6127 | 0.7735 | 0.4942 |
| hybrid | 0.3582 | 0.6570 | 0.8014 | 0.5144 |
| bm25+rerank | 0.3931 | 0.5815 | 0.7389 | 0.5610 |
| zeroshot-bge-small+rerank | 0.3971 | 0.6127 | 0.7735 | 0.5658 |
| hybrid+rerank | 0.4054 | 0.6570 | 0.8014 | 0.5717 |

- **Zero-shot dense beats BM25, but only modestly**: NDCG@10 +0.0167 [+0.0122, +0.0213].
- **Hybrid (RRF) beats both single retrievers** on every metric. Against zero-shot dense:
  NDCG@10 +0.0221 [+0.0188, +0.0255] and Recall@100 +0.0443 [+0.0407, +0.0479].
- **The cross-encoder is the largest single gain.** hybrid+rerank vs hybrid: NDCG@10 +0.0472
  [+0.0437, +0.0506]. Reranking cannot change Recall@100 at depth 100, so recall gaps between
  first stages carry through unchanged.
- **After reranking, the first stage still matters**: hybrid+rerank beats bm25+rerank by +0.0123
  NDCG@10 [+0.0107, +0.0140], because it hands the reranker better candidates.
- On the 1,000-query dev split the same ordering holds, but some small gaps are not
  significant after Holm correction (e.g. zero-shot vs BM25 NDCG@10, p_Holm = 0.058).

## Cost (from `timings.json`)

- Embedding the 482,105-item catalogue with bge-small (fp16, T4): 887 s.
- Reranking 8,956 test queries × 100 candidates: 949–967 s per first stage.
- BM25 index build: 93 s; BM25 search over the test split: 222 s (CPU).

## Limitations

- One run, no training seeds: there is nothing to vary for these untrained baselines, so
  `seed_spread.csv` is empty and the CIs reflect query sampling only.
- `rankings.parquet` (55 MB: each run's top 100 per query, `keep_top: 100`) is not
  committed; its SHA-256 is in `rankings.parquet.sha256` and the file is in the Kaggle kernel
  output. The tables are generated from the committed `summary.csv`, `pairwise.csv` and
  `timings.json`; `per_query.parquet` (also committed) holds the per-query metrics behind the
  paired tests.
- The cross-encoder is trained on MS MARCO (research-use terms, ADR-0006).
