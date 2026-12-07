# M4 results: reranker serving on CPU (ONNX FP32/INT8, Qwen3 prefix KV)

Raw data, generated tables and the runner log:

- MiniLM-L6 cross-encoder: [`results/m4-serving-cpu/20261207T062510Z/`](../../results/m4-serving-cpu/20261207T062510Z/)
  ([tables](../../results/m4-serving-cpu/20261207T062510Z/tables.md))
- Qwen3-Reranker-0.6B: [`results/m4-serving-qwen-cpu/20261207T091828Z/`](../../results/m4-serving-qwen-cpu/20261207T091828Z/)
  ([tables](../../results/m4-serving-qwen-cpu/20261207T091828Z/tables.md))

Tables regenerate with `uv run python -m analysis.serving_report <dir>`.

## Setup

- **Hardware**: Kaggle CPU session, `Intel(R) Xeon(R) CPU @ 2.20GHz`, 4 vCPU, 31.3 GB RAM, no GPU.
  The full manifest is in each `manifest.json`.
- **Software**: torch 2.15.0, transformers 5.26.0, onnxruntime 1.32.0, Python 3.12.3.
- **Commit**: `e7b68b5`, tagged `run/e7b68b5`.
- **Workload**: ESCI dev split, judged-rerank requests.
  - MiniLM: 300 requests, 6,231 pairs, 3 repetitions.
  - Qwen: 40 requests, 804 pairs, 3 repetitions.
- **Quality**: paired NDCG@10 against the first row, with bootstrap CI and randomisation test (ADR-0003).
- **Cost**: the $/1M pairs column uses an assumed $0.19/h (GCP n1-standard-4 list price). It is a
  conversion of measured throughput, not a measured bill.

## What we found

MiniLM-L6 (FP32 unless stated):

| config | pairs/s median [min–max] | vs naive | NDCG@10 Δ [95% CI] |
|---|---|---|---|
| naive | 16.1 [15.4–16.4] | 1.00× | — |
| +batched-forward | 14.0 [13.8–14.1] | 0.87× | +0.0000 [+0.0000, +0.0000] |
| +batch-tokenize | 13.9 [13.8–14.1] | 0.86× | +0.0000 [+0.0000, +0.0000] |
| +micro-batch+buckets | 15.5 [15.4–16.4] | 0.96× | +0.0000 [+0.0000, +0.0000] |
| +gc-freeze | 15.7 [15.5–16.2] | 0.98× | +0.0000 [+0.0000, +0.0000] |
| +onnx-fp32 | 14.0 [11.2–14.2] | 0.87× | +0.0000 [+0.0000, +0.0000] |
| +onnx-int8 | 17.5 [17.2–17.6] | 1.09× | −0.0007 [−0.0051, +0.0034] |

All values are copied from `tables.md`; the raw per-repetition numbers are in `throughput.csv`.

- **On this CPU, none of the GPU-oriented optimisations help.** Batching the forward pass and
  tokenisation is slightly *slower* than one pair at a time (0.86–0.87×). Micro-batching with
  length buckets recovers part of that (0.96×), and `gc.freeze` does not change throughput
  (the median over repetitions of each run's longest GC pause is under 1 ms in every row; the
  longest single pause in any repetition is 2.2 ms, in +batched-forward). The likely reason is that on 4 vCPU the matrix
  multiplications are already compute-bound at batch 1, so padding a batch adds work without
  improving parallelism. We have not profiled this, so it is a hypothesis.
- **ONNX Runtime FP32 is slower than PyTorch here (0.87×).** **Dynamic INT8 is the only win:
  1.09×, with no significant quality change** (Δ NDCG@10 −0.0007, CI includes 0, p = 0.73).
- **Open-loop latency is worse with micro-batching.** At 0.6 req/s (the `0.8xnaive` point: 80%
  of the naive closed-loop request rate, so the queue is busy but stable), median p99 rises
  from 6,346 ms (naive) to 7,816 ms (+micro-batch+buckets). Each repetition completed only
  12–20 requests, so each p99 is close to that repetition's maximum; treat the gap as
  indicative. A plausible reason is that batched forwards on this CPU are slower per pair.
- **Qwen3-Reranker-0.6B is impractical on this CPU.** Throughput is 0.36 pairs/s naive. The
  batched single-forward stack is slower (0.29 pairs/s, 0.81×). Shared-prefix KV reuse brings
  it back to 0.37 pairs/s (1.03× vs naive). NDCG@10 is identical across the three rows (0.7290).
  The batched single-forward slowdown is the same padding effect, larger for long LLM prompts.

## Limitations

- **Engine version**: this run used the engine at `e7b68b5`, before the M3 review fixes. Those
  fixes changed one behaviour that matters here: a micro-batch can no longer exceed
  `max_batch_pairs`. In the earlier engine, the request that crossed the limit was added to the
  batch, so the micro-batch rows ran batches of up to 128 + one request. Error handling also
  changed, but it does not affect these timings.
- **CPU thread settings** (torch intra-op threads, ONNX Runtime threads) were left at their
  defaults and are not recorded in the manifest.
- **Platform**: Kaggle CPU sessions are shared VMs. The repetition spread is in the tables
  (for example naive 15.4–16.4 pairs/s across three repetitions). Absolute numbers are
  specific to this VM; only the relative comparisons are meant to carry over.
- **No profile was taken**, so the explanations above are hypotheses, not measurements.
