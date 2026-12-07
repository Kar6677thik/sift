# ADR-0002: Kaggle T4 for all heavy work; laptop for development only

- Status: accepted
- Date: 2026-12-07

## Context

The brief plans around Megatron's GTX 1050 (2 GB, Pascal). Megatron is not available for this
project, and the development laptop must not carry sustained benchmark or training load. Kaggle
notebooks offer an NVIDIA T4 (16 GB, Turing, tensor cores) with 4 vCPUs, up to 12 h per session
and a weekly GPU quota.

## Decision

- Training, catalogue embedding, index sweeps and every benchmark run on Kaggle, pushed by
  `deploy/kaggle/push.py` from a clean, committed tree (the runner refuses any other commit).
- Raw results, logs and a hardware/software manifest are downloaded and committed under
  `results/<experiment>/<timestamp>/`.
- Precision: the T4 has tensor cores, so FP16 is a real option there (unlike Pascal). The default
  is FP32 for the retriever training and the cross-encoder ablation baseline so numerics are
  comparable; FP16 is measured as a separate model-compression row. The Pascal FP32 rule from the
  brief no longer applies.
- CPU results (4 Kaggle vCPUs) and GPU results (T4) are reported in separate tables.
- k3s on Megatron is replaced by Kubernetes manifests that CI deploys to a kind cluster with a
  small demo catalogue; no long-running cluster is part of the deliverable.
- Hourly costs used for "cost per 1M items": the on-demand price of a comparable cloud T4
  instance, stated with its source in the results note; Kaggle itself is free.

## Alternatives

- Colab: similar GPUs but no CLI-driven, commit-pinned batch runs.
- Laptop CPU: violates the no-sustained-load rule and is not representative.

## Consequences

- The weekly GPU quota bounds the number of runs; experiments are sized to fit (e.g. ≤ 3 seeds).
- Absolute numbers are T4-specific; the README reports relative speedups with that caveat.
