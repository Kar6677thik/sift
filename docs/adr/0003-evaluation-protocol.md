# ADR-0003: Evaluation protocol and significance testing

- Status: accepted
- Date: 2026-12-07

## Context

Most retrieval comparisons in portfolio projects report a single mean per system. With ~9k test
queries and per-query metrics that are heavy-tailed and bounded, small mean differences can be
noise. The brief requires a paired test for every quality claim and forbids tuning on test.

## Decision

- **Data**: ESCI US, reduced version (`small_version == 1`), pinned by commit and SHA-256.
  Dev = 1,000 train queries chosen by a seeded hash of `query_id`; they are removed from
  training. Every choice (thresholds, epochs, depths) is made on dev; test is run once per
  configuration and reported as is.
- **Gains** E/S/C/I = 1.0/0.1/0.01/0; unjudged items gain 0. **Relevant set** for Recall@k and
  MRR = Exact items; queries with no Exact item are excluded from recall/MRR means (but kept for
  NDCG, where they contribute 0 only if they have no positive gain at all).
- **Metrics**: NDCG@10 (graded), Recall@100, Recall@500, MRR@10, saved per query.
- **Tests**: for every pair of systems in an experiment, on every metric:
  - paired percentile bootstrap (10,000 resamples) 95% CI of the mean difference;
  - paired two-sided randomisation (sign-flip) test, 10,000 permutations, p = (c+1)/(R+1);
  - Holm–Bonferroni correction across the pairs of one metric within one split.
  A difference is called significant only when the Holm-adjusted p < 0.05.
- **Seeds**: RNG seeds for splits, resampling and training are in the experiment config.
  Training variance (seed-to-seed) is reported separately from query sampling variance.

## Alternatives

- Paired t-test: assumes normal differences; per-query NDCG differences are not.
- Wilcoxon signed-rank: tests a median shift, not the mean we report.
- No correction: with 5–10 systems, 10–45 pairs per metric inflate false positives.

## Consequences

- Tables carry CIs and adjusted p-values; null results are reported as "no significant
  difference", never as "slightly better".
- Unjudged-item bias: dense retrievers can surface relevant unjudged products and be penalised.
  Stated as a limitation in the README.
