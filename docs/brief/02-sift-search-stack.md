# Project 2: Sift, two-stage neural search with a fast reranker serving engine

> Paste everything below the line into a new session in an empty repo. Put `RULES.md` in the repo root as `CLAUDE.md` and `AGENTS.md` first.

---

You are helping me build **Sift**, a two-stage product-search system in Python:
- embedding-based candidate retrieval (a two-tower model with hard-negative mining, served from an ANN index)
- followed by a cross-encoder / small-LLM reranker behind a serving engine I optimise one technique at a time

Follow `CLAUDE.md` / `AGENTS.md` strictly, especially the authorship rules and the rules on honest benchmarks.

## Problem and inspiration (cite in the README)

- **Airbnb, *Embedding-Based Retrieval for Airbnb Search*.**
  - Two-tower model: item embeddings are computed offline in a daily batch, and only the query tower runs online.
  - The model narrows a huge inventory to a small pool for expensive rankers.
  - Positives are booked homes. Negatives are homes the user saw or wishlisted but did not book, because random negatives "made the problem too easy".
- **LinkedIn, MLSys 2026 paper on serving a small-LLM cross-encoder for semantic job search.**
  - It scores ~3.15M items/sec.
  - Pruning (600M → 375M params) plus RL-trained document summarisation took throughput from 330 → 1,530 items/s per H100 (4.6×) at < 2% NDCG@10 loss.
  - Serving-engine fixes for this prefill-only workload:
    - batch tokenisation (5.2× at batch 8)
    - skipping the decode loop (33 → 20 ms)
    - fewer CPU–GPU syncs (p99 6,220 → 454 ms at 100 RPS)
    - `gc.freeze()` to remove 100–300 ms GC stalls
    - in-batch shared-prefix KV reuse (~+33%)
  - Document compression beat model pruning on the quality/throughput trade-off.

## Goal

Build the full pipeline on public data and reproduce the *trends* at small scale:
1. Show that hard negatives matter, with a rigorous ablation.
2. Show what each serving optimisation buys, with an ablation table.
3. **Twist:** quantify the context-compression vs model-compression trade-off on my hardware, and use paired significance tests for every quality claim (most portfolio projects skip statistics).

## Data and models

- **Primary dataset: Amazon ESCI (Shopping Queries Dataset), English subset.**
  - Graded labels Exact / Substitute / Complement / Irrelevant, mapped to gains 1.0 / 0.1 / 0.01 / 0.
  - Use the official train/test split, plus a dev split carved from train. Never tune on test.
  - The explicit "Irrelevant" labels are the analogue of Airbnb's seen-but-not-booked negatives.
- **Optional second dataset:** MS MARCO passage (dev subset), to show the method generalises.
- **Retriever base:** a small open bi-encoder (e.g. `bge-small-en-v1.5` or `e5-small-v2`), fine-tuned with sentence-transformers.
- **Rerankers:**
  - a classic cross-encoder baseline (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
  - a small LLM reranker scored via the yes/no-token logit (e.g. `Qwen3-Reranker-0.6B`)
- **Compute.** Megatron has an **NVIDIA GTX 1050** (Pascal, compute capability 6.1, ~2 GB VRAM; check with `nvidia-smi`). Plan around its limits:
  - **PyTorch:** newer CUDA wheels are dropping Pascal. Pin a build that still ships `sm_61` and verify it with `torch.cuda.get_arch_list()` in CI or setup.
  - **Use FP32.** Pascal consumer cards have no tensor cores and very slow FP16 math, so mixed precision gives no speedup here. Record this as an ADR.
  - **Bi-encoder fine-tuning** (~33M parameters) fits locally with small batches. Use `CachedMultipleNegativesRankingLoss` (gradient caching) so the in-batch negative count stays large despite 2 GB VRAM.
  - **The 0.6B LLM reranker** doesn't fit comfortably in FP32 on 2 GB. Benchmark it on CPU (and/or a llama.cpp GGUF build), and run any heavy fine-tuning or summariser training on free Kaggle/Colab GPUs (T4/P100).
  - **The MiniLM cross-encoder** runs well on the 1050, so it's the main GPU serving benchmark.
  - Report CPU and GTX 1050 results separately, and always record the hardware.

## Functional requirements

1. **Ingestion and versioning.** Load and clean the catalogue and the query/label sets. Every derived artifact (dataset splits, models, embeddings, indexes) is versioned with a content hash and manifest in `artifacts/`.
2. **Baselines.** BM25 (e.g. `bm25s`) and an off-the-shelf zero-shot bi-encoder.
3. **Two-tower training** with a negative-sampling ablation. Each strategy is its own pluggable class:
   - (a) random negatives
   - (b) in-batch only (MultipleNegativesRankingLoss)
   - (c) BM25-mined hard negatives
   - (d) ESCI-labelled Irrelevant negatives
   - (e) mined hard negatives with **false-negative filtering** (drop candidates a cross-encoder scores above a threshold)
4. **Offline item tower.** A batch job embeds the catalogue and builds the index, emulating a nightly rebuild. The online path runs only the query tower.
5. **ANN indexes behind one port:**
   - exact search (FAISS flat) as ground truth
   - FAISS HNSW
   - FAISS IVF-PQ
   - optionally hnswlib
   - sweep efSearch / nprobe to produce recall-vs-QPS curves, plus index build time and memory
6. **Reranker serving engine** (FastAPI, prefill-only scoring). Implement each optimisation as a toggleable stage and measure it in isolation and cumulatively:
   1. naive per-pair scoring (baseline)
   2. batched tokenisation
   3. dynamic micro-batching (time/size window) with length-bucketing to cut padding
   4. score from a single forward pass on the yes/no logits (no `generate()`, no decode loop)
   5. `gc.freeze()` after warm-up, with GC-pause histograms before and after
   6. **shared query-prefix KV reuse** for the LLM reranker: compute the query prefix once and expand its `past_key_values` across N candidate documents (prompt order must put the query before the document)
   7. ONNX Runtime / int8 quantisation
   8. optional: a C++ (nanobind) tokenise-and-pack path, **only if** profiling shows tokenisation or batching is the hotspot
7. **Context-compression twist.** Precompute compressed item texts offline:
   - title-only
   - truncation
   - extractive (key attributes)
   - a small-LLM summary
   Measure NDCG@10 vs reranker throughput for each, and compare against model compression (quantisation / smaller reranker). Stretch goal: a small KL-to-ranker distillation of the summariser, in the spirit of the LinkedIn paper.
8. **Search API.**
   - `GET /search?q=&k=` runs: query tower → ANN top-K → optional BM25 hybrid fusion (RRF) → rerank top-N → results with per-stage timings.
   - Health, readiness and metrics endpoints.
   - Per-stage latency budget, with SLOs set *after* measuring the M1 baseline.
9. **Evaluation harness.**
   - NDCG@10, Recall@100/500, MRR@10, per-query results saved.
   - **Paired bootstrap or randomisation tests** between every pair of variants, with confidence intervals.
   - One command regenerates every table and plot.

## Experiments to report

- **Retrieval:** Recall@100/500 and NDCG@10 after rerank for BM25, zero-shot, negative strategies a–e, and hybrid. Include significance tests.
- **ANN:** recall@k vs QPS curves, build time, memory, for each index type.
- **Serving ablation table:** items/s, p50/p99 latency at fixed open-loop RPS, GC-pause p99, NDCG@10 (must not regress beyond a stated tolerance), and cost per 1M items scored (estimated from hardware hourly cost).
- **Compression:** the quality vs throughput Pareto plot for context compression vs model compression.
- **End to end:** `/search` p50/p95/p99 under load, with a per-stage breakdown.

## Non-goals

Personalisation, online learning, distributed indexes, user accounts, a UI beyond a minimal demo page.

## Suggested layout

```
src/sift/
  domain/        # Query, Item, Candidate, RankedResult, metrics math (pure), negative-sampling policies
  application/   # TrainRetriever, BuildIndex, Search, Rerank, Evaluate use cases + ports
  adapters/      # bm25, sentence_transformers_encoder, faiss_index, hnswlib_index, hf_reranker, onnx_reranker, artifact_store
  serving/       # batcher, scheduler, optimisation stages (each a strategy), gc control
  entrypoints/   # fastapi app, typer CLI (train, index, eval, bench, serve)
  bootstrap.py
native/           # optional nanobind extension + pure-python fallback
experiments/      # YAML configs
analysis/         # scripts -> plots/tables from raw results
deploy/           # Dockerfiles (retriever, reranker), k8s manifests, grafana dashboard
docs/             # design.md, roadmap.md, adr/
```

## Milestones (each ends with green `make check` and a short results note)

- **M0: Skeleton.** Repo, tooling, CI, ADR-0001 (architecture), `docs/design.md` (data flow, latency budget, capacity estimates for catalogue size and index memory). I review before feature code.
- **M1: Baselines.** Data pipeline, artifact versioning, BM25 and zero-shot baselines, evaluation harness with significance tests.
- **M2: Retriever.** Two-tower training with negative strategies a–e, offline item tower, ANN indexes and recall-vs-QPS curves.
- **M3: Reranker serving.** Baseline reranker serving, then optimisations 1–5, each with an ablation row.
- **M4: Advanced optimisations.** Shared-prefix KV reuse, ONNX/int8, and (only if profiling justifies it) the C++ path.
- **M5: Compression twist.** Context-compression experiments and the Pareto plot.
- **M6: Ship.** End-to-end `/search` service, k3s deployment on Megatron, Grafana dashboard, README with results and limitations, 2-minute demo script.

## Definition of done

- `make reproduce` rebuilds every headline table from raw data (training may point at saved checkpoints with documented hashes).
- The README states the hardware, models, dataset versions and an honest scope ("relative speedups on CPU with a 0.6B reranker, not LinkedIn-scale absolutes").

Start with **M0**. Ask me about GPU availability and disk space for the dataset and indexes before writing the design doc.
