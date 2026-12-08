# M2 results: ANN indexes, recall against exact search vs QPS

Raw data, generated table and plot: [`results/m2-ann/20261207T202006Z/`](../../results/m2-ann/20261207T202006Z/)
([tables](../../results/m2-ann/20261207T202006Z/tables.md)). Regenerate with `make reproduce`.

![recall vs QPS](../../results/m2-ann/20261207T202006Z/recall_qps.png)

## Setup

- **Hardware**: Kaggle, faiss-cpu 1.16.1 on 4 vCPU (`Intel(R) Xeon(R) CPU @ 2.00GHz`), 31.3 GB
  RAM. The T4 is only used to embed the catalogue (914 s, the figure in `timings.json`) and
  the 8,956 test queries (not timed separately).
- **Commit**: `80a405d`, seed 1234, dataset digest `f26a1cf5722d2cf0`.
- **Vectors**: zero-shot `BAAI/bge-small-en-v1.5`, 384-d, 482,105 items; 8,956 test queries.
- **Measures**: every search returns the top 100 (`k: 100`); recall@10 against exact (flat)
  search uses the first 10. Batched QPS over all queries on 4 threads (3 repetitions, median
  [min–max]); single-query latency over 1,000 queries on 1 thread.
- **Size** is the serialized index (`faiss.serialize_index`), a proxy for resident memory, not
  a measurement of it.
- **Encoder precision**: fp16 (the `AnnExperiment` default; this run's `config.yaml` leaves it
  implicit, and later runs record it in `timings.json`).

## What we found

| index | param | recall@10 vs exact | batch QPS | single-query p99 ms | serialized MiB | build s |
|---|---|---|---|---|---|---|
| flat | — | 1.0000 | 429 [427–430] | 63.651 | 706 | 0.6 |
| HNSW M=32, efC=200 | efSearch 64 | 0.9422 | 6385 [6334–6452] | 0.741 | 831 | 184.8 |
| HNSW M=32, efC=200 | efSearch 128 | 0.9666 | 3767 [3681–3780] | 1.140 | 831 | 184.8 |
| HNSW M=32, efC=200 | efSearch 512 | 0.9903 | 1169 [1164–1172] | 3.517 | 831 | 184.8 |
| IVF-PQ nlist=2048, 48×8 bit | nprobe 16 | 0.5335 | 12084 [12011–12280] | 0.532 | 29 | 25.3 |
| IVF-PQ nlist=2048, 48×8 bit | nprobe 256 | 0.5655 | 1014 [1001–1031] | 3.768 | 29 | 25.3 |

Selected rows; the full sweep is in `tables.md`.

- **HNSW is the practical choice at this scale.** At efSearch 128 it keeps 96.7% of the exact
  top-10 at 8.8× the flat index's batch QPS, and single-query p99 drops from 63.7 ms to 1.1 ms.
  Its serialized size is 18% over flat (831 vs 706 MiB).
- **IVF-PQ is 24× smaller serialized (29 MiB) but its recall stalls at about 0.57.** Raising nprobe from
  32 to 256 adds only 0.018 recall, so within the measured range (up to 256 of 2,048 lists)
  the probe count is not what limits it. The likely cause is
  the product quantiser: 48 sub-quantisers of 8 dimensions with 8-bit codes cannot separate
  near neighbours this close. Re-scoring the IVF-PQ shortlist with full vectors is the usual
  remedy; we did not test it. We keep this as a negative result for this configuration, not
  for IVF-PQ in general.
- The size estimates in `docs/design.md` §6 were close: flat 741 MB estimated vs 741 MB
  serialized (706 MiB); HNSW ~0.86 GB estimated vs 872 MB serialized; IVF-PQ ~30 MB estimated
  vs 31 MB serialized.

## Limitations

- CPU-only FAISS on 4 vCPU; absolute QPS depends on the host. Ratios between indexes are the
  useful part.
- One HNSW and one IVF-PQ build configuration; no parameter search over M, nlist or code size.
- Recall is against exact search with the same embeddings, not against relevance labels.
  End-to-end quality uses exact search in M1/M2 and HNSW with efSearch 128 in the served stack (M6).
