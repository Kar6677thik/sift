# ADR-0007: A static search console served by the API

- Status: accepted
- Date: 2026-12-09

## Context

The project needs a visual demo of `/search` for the README video and for anyone running `make up`. The API already returns everything worth showing (ranked results, per-stage `timings_ms` and the `degraded` list), but a terminal with `curl` output does not show where a request spends its time or what the reranker changed. Hand-written descriptions of the stack would drift from what a given process actually loaded.

## Decision

- The API serves a single-screen console at `GET /`, with its files under `/ui` (`src/sift/entrypoints/ui`: one HTML page, one stylesheet, one script, one SVG mark). It calls only public endpoints: `/search`, `/readyz` and a new `GET /info`.
- `GET /info` returns what the process serves: catalogue size, encoder, index, whether BM25 is loaded, reranker and rerank depth, per-stage deadlines, and demo mode. `bootstrap.py` builds it from the same settings and artifacts it wires, so the console never hardcodes the stack.
- `add_console(app, info)` registers both routes. `create_app` stays the API alone, so tests and other entrypoints can build the API without the console.
- To show what reranking changed, the console asks for the same query in first-stage order (`rerank=false`, `k` = rerank depth) after the main request completes, never concurrently, so the second request cannot slow the one being timed.
- No framework, bundler or package manager: plain HTML, CSS and JavaScript with no build step. The page loads IBM Plex Sans and Mono from Google Fonts and falls back to system fonts offline.

## Alternatives

- **A separate frontend app** (React or similar, its own build and container): more tooling and a second deployable for one screen.
- **A notebook or terminal recording only**: shows the JSON but not the latency breakdown or the rerank movement, and cannot be used by someone running the service.
- **Grafana alone**: shows aggregates over many requests, not what happened to one query.

## Consequences

- The service image carries four small static files, and `GET /` returns HTML instead of a 404.
- `GET /info` is part of the public API contract ([design §4](../design.md#4-api-contracts)). It publishes the configured model references as they are, so a deployment that loads models from private repositories or local paths exposes those names to anyone who can reach the service; such a deployment should restrict access to `/info` or treat the names as public. The console needs `/info` to offer reranking: when it cannot read it, the console searches in first-stage order only. If reranker warm-up fails, `/info` stops reporting a reranker so the console disables the control.
- With reranking on, each console search makes two `/search` calls; scripted clients and load tests are unaffected.
- The console has no automated browser test. Its routes are covered by unit tests; its rendering was checked by hand at 1440, 768 and 390 px.
