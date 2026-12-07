# ADR-0004: Negative-sampling ablation protocol

- Status: accepted
- Date: 2026-12-07

## Context

Airbnb's EBR paper reports that random negatives "made the problem too easy" and that
negatives drawn from what the user saw but did not book worked better. The brief asks for a
rigorous five-way ablation (random, in-batch, BM25-mined, ESCI-Irrelevant, mined + false-negative
filter) on ESCI, where "Irrelevant" labels play the role of seen-but-not-booked.

## Decision

- **Model and loss**: `BAAI/bge-small-en-v1.5` (33M params, shared towers), fine-tuned with
  `CachedMultipleNegativesRankingLoss` (in-batch negatives plus at most one explicit negative per
  example), batch 128, mini-batch 32, 1 epoch, lr 2e-5, 10% warm-up, max length 256, FP32,
  `NO_DUPLICATES` batch sampler. Identical for all strategies; only the explicit negative
  differs.
- **Positives**: Exact-labelled items of train queries. Substitutes are neither positives nor
  negatives (they are excluded from every negative pool, with Complements).
- **Mining**: BM25 top-30 over the full catalogue for each train query; candidates judged E/S/C
  are removed; one is sampled uniformly per example.
- **False-negative filter (e)**: drop mined candidates whose MiniLM-L6 cross-encoder score is at
  or above the **median cross-encoder score of dev Exact pairs**. The threshold is fixed by dev
  data before any test evaluation; the dropped share is reported.
- **Fallbacks**: when a strategy's source is empty for a query (no Irrelevant label, nothing left
  after filtering), it samples a random negative; the fallback rate is reported per strategy.
- **Seeds**: 3 training seeds per strategy. Significance tests use the per-query metric averaged
  over seeds; the across-seed mean and standard deviation of each metric are written to
  `seed_spread.csv`, separate from the query-bootstrap CIs. Rerank is applied to seed 1 of each
  strategy only (GPU budget), stated in the results.
- **Evaluation precision**: catalogue embedding and the evaluation cross-encoder run in FP16 on
  the T4 for every system alike, for throughput. The FP16-vs-FP32 ranking difference is not
  measured separately here; because every system shares it, it does not favour one strategy.

## Alternatives

- Tuning the filter threshold for downstream NDCG on dev: more compute, risk of overfitting dev.
- Multiple negatives per example: confounds strategy with negative count.

## Consequences

- One epoch is a budget choice; results describe that regime, not convergence.
- The comparison is fair across strategies but not to the base model's original training data.
- In-batch negatives are not label-aware: another row's positive can be a Substitute or
  Complement for the current query and still act as its in-batch negative. The no-duplicates
  sampler only removes repeated texts. Every strategy uses the same in-batch term, so this
  affects all arms alike; the share of such batch collisions is not yet measured. A
  label-aware batch sampler or loss mask is the fix if it turns out to matter.
