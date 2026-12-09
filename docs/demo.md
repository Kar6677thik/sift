# Two-minute demo

A scripted walkthrough of the `/search` service. Demo mode needs no model downloads: it serves
the bundled 40-item catalogue (`deploy/demo/catalogue.csv`) with a hashing encoder and BM25,
so it runs on any laptop. The real stack (bge-small, HNSW, MiniLM reranker) uses the same code
path with `SIFT_DEMO=false` and built artifacts.

## 0:00 Start the service

Needs uv 0.13.7 (pinned by `required-version` in `pyproject.toml`) and a `make setup` run.

```bash
make up    # SIFT_DEMO=true, listens on :8000 and stays in the foreground
```

Open <http://localhost:8000> for the search console: it runs the same `/search` calls and draws
each response's per-stage timings and skipped stages (ADR-0007).

Run every command below in a second terminal, from the repository root (the JSON formatting
uses the project's Python through `uv run`).

## 0:15 A search, with per-stage timings

```bash
curl -s 'localhost:8000/search?q=running%20shoes&k=3' | uv run python -m json.tool
```

The response lists results plus `timings_ms` for each stage that ran (`encode`, `ann`, `total`)
and a `degraded` list, empty when every stage answered in time.

## 0:35 Hybrid retrieval

```bash
curl -s 'localhost:8000/search?q=coffee%20mug&k=2&hybrid=true' | uv run python -m json.tool
```

`hybrid=true` adds BM25 and reciprocal rank fusion; `timings_ms` now includes `bm25` and
`fusion`. Scores are RRF scores (sum of 1/(60 + rank)).

## 0:55 Input validation

```bash
curl -s -o /dev/null -w '%{http_code}\n' 'localhost:8000/search?q=&k=3'      # 400: empty query
curl -s -o /dev/null -w '%{http_code}\n' 'localhost:8000/search?q=mug&k=999' # 400: k out of range
```

## 1:10 Health and readiness

```bash
curl -s localhost:8000/healthz   # liveness
curl -s localhost:8000/readyz    # ready once a first-stage retriever is loaded
```

A reranker that fails to load does not make the pod unready: `/search` keeps serving the
first-stage order and reports `"rerank"` in `degraded` (design §4–5).

## 1:25 Metrics

```bash
curl -s localhost:8000/metrics | grep '^sift_'
```

RED metrics per endpoint (`sift_requests_total`, `sift_request_seconds`), per-stage latency
(`sift_stage_seconds`) and fallbacks (`sift_degraded_total`, which appears after the first
degraded response). `deploy/grafana/sift-search.json` charts them: request rate by status, error
ratio, `/search` and per-stage latency, degraded responses by stage, `/rerank` latency, and pod
USE panels.

## 1:45 Where the numbers come from

```bash
make reproduce   # regenerate every results table from results/
```

Each results note in `docs/results/` links its raw data, commit, config, seed and hardware
manifest. Stop the service with Ctrl+C.
