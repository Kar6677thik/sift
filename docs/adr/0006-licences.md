# ADR-0006: Licences of data and model weights

- Status: accepted
- Date: 2026-12-07

## Context

CLAUDE.md requires a licence check for model weights and datasets. Sift's code is MIT; it
downloads, but never redistributes, the following.

## Decision

| artifact | used for | licence (as stated by the publisher) |
|---|---|---|
| Amazon Shopping Queries Dataset (ESCI), `amazon-science/esci-data` | all experiments | Apache-2.0 |
| `BAAI/bge-small-en-v1.5` | two-tower retriever (base and fine-tuned) | MIT |
| `cross-encoder/ms-marco-MiniLM-L-{2,6,12}-v2` | reranker | Apache-2.0 |
| `Qwen/Qwen3-Reranker-0.6B` | LLM reranker | Apache-2.0 |
| `Qwen/Qwen2.5-0.5B-Instruct` | offline item summaries (context compression) | Apache-2.0 |

- No dataset rows or weights are committed. Fine-tuned retriever checkpoints stay in the
  (git-ignored) artifact store; committed results contain only IDs, scores and metrics.
- The MS MARCO-trained cross-encoders inherit MS MARCO's research-oriented terms for their
  training data; Sift uses them for research benchmarking only, and this is stated in the README.
- The demo catalogue in `deploy/demo/catalogue.csv` is hand-written synthetic data, not ESCI rows.

## Consequences

Any new model or dataset needs a row here before it is used in a committed experiment.
