"""End-to-end load test: build the index offline, start ``sift serve``, drive ``/search``.

The load generator is open-loop (Poisson arrivals, latency measured from the scheduled send
time) and runs in this process; the server is a separate process, as in production.
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import time
import uuid
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import pandas as pd
import structlog

from sift import bootstrap
from sift.adapters.faiss_index import IndexSpec
from sift.entrypoints.experiments.results import new_result_dir, write_json

if TYPE_CHECKING:
    from pathlib import Path

    from sift.entrypoints.experiments.config import E2eExperiment

log = structlog.get_logger()
POLL_S = 2.0


async def _load(base: str, queries: list[str], exp: E2eExperiment, rps: float,
                seed: int) -> list[dict[str, Any]]:  # fmt: skip
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1.0 / rps, size=int(rps * exp.duration_s * 1.5) + 16))
    arrivals = arrivals[arrivals < exp.duration_s]
    rows: list[dict[str, Any]] = []
    limits = httpx.Limits(max_connections=512, max_keepalive_connections=512)
    async with httpx.AsyncClient(base_url=base, timeout=exp.request_timeout_s,
                                 limits=limits) as client:  # fmt: skip
        start = time.perf_counter()

        async def one(i: int, at: float) -> None:
            params: dict[str, str | int] = {
                "q": queries[i % len(queries)],
                "k": 10,
                "hybrid": str(exp.hybrid).lower(),
            }
            row: dict[str, Any] = {"i": i}
            try:
                r = await client.get("/search", params=params)
                row["status"] = r.status_code
                if r.status_code == 200:  # noqa: PLR2004
                    body = r.json()
                    row |= {f"stage_{k}_ms": v for k, v in body["timings_ms"].items()}
                    row["degraded"] = ",".join(body["degraded"])
            except httpx.HTTPError as exc:
                row["status"] = -1
                row["error"] = type(exc).__name__
            row["latency_ms"] = (time.perf_counter() - (start + at)) * 1e3
            rows.append(row)

        tasks = []
        for i, at in enumerate(arrivals):
            delay = start + float(at) - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(one(i, float(at))))
        await asyncio.gather(*tasks)
    return rows


def _port_free(port: int) -> None:
    """Refuse to start when something already listens there: it would answer our probes.

    Binds with the same address reuse as the server's listener, so a port left in TIME_WAIT
    by a previous run counts as free and only a live listener fails the probe.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # Windows' SO_REUSEADDR would let us bind over a live listener; it has an exclusive flag
        flag = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
        s.setsockopt(socket.SOL_SOCKET, flag if flag is not None else socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError as exc:
            msg = f"port {port} is in use; the benchmark must talk to the server it starts"
            raise RuntimeError(msg) from exc


def _alive(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        msg = f"server exited with {proc.returncode}; results would not describe it"
        raise RuntimeError(msg)


def _ours(base: str, instance: str) -> bool:
    """True when the server on the port is the one this run started (per-run identity)."""
    try:
        body = httpx.get(f"{base}/healthz", timeout=POLL_S).json()
    except (httpx.HTTPError, ValueError):
        return False
    return isinstance(body, dict) and body.get("instance") == instance


def _check_ours(base: str, proc: subprocess.Popen[bytes], instance: str) -> None:
    _alive(proc)
    if not _ours(base, instance):
        msg = "another server answers on the benchmark port; results would not describe ours"
        raise RuntimeError(msg)


def _wait_ready(base: str, proc: subprocess.Popen[bytes], timeout: float, instance: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        _alive(proc)
        try:
            ready = httpx.get(f"{base}/readyz", timeout=POLL_S).status_code == 200  # noqa: PLR2004
        except httpx.HTTPError:
            ready = False
        if ready:
            _check_ours(base, proc, instance)
            return
        time.sleep(POLL_S)
    msg = "server not ready in time"
    raise TimeoutError(msg)


def run_e2e(exp: E2eExperiment, *, dataset_digest: str, store_root: Path, results_root: Path,
            raw_config: dict[str, Any]) -> Path:  # fmt: skip
    """Execute the load test and write ``requests.parquet`` and ``summary.csv``."""
    out = new_result_dir(results_root, exp.name, raw_config | {"dataset_digest": dataset_digest})
    store = bootstrap.artifact_store(store_root)
    t0 = time.perf_counter()
    index_digest, report = bootstrap.index_artifact(
        store, dataset_digest, model=exp.model, query_prefix=exp.query_prefix,
        spec=IndexSpec(exp.index_kind),
    )  # fmt: skip
    offline = {"index_digest": index_digest, "items": report.items, "embed_s": report.embed_s,
               "index_s": report.index_s, "total_s": time.perf_counter() - t0}  # fmt: skip
    queries = list(bootstrap.dataset(store, dataset_digest).queries(exp.split, exp.queries).texts)
    instance = uuid.uuid4().hex
    # pinned explicitly: an inherited SIFT_DEMO or reranker setting would change what is measured
    env = os.environ | {
        "SIFT_DEMO": "false", "SIFT_RERANKER_KIND": "cross-encoder", "SIFT_INSTANCE_ID": instance,
        "SIFT_DATASET": dataset_digest, "SIFT_INDEX": index_digest,
        "SIFT_INDEX_SEARCH_PARAM": str(exp.index_search_param),
        "SIFT_RERANKER_MODEL": exp.reranker_model, "SIFT_RERANKER_DTYPE": exp.reranker_dtype,
        "SIFT_RERANK_DEPTH": str(exp.rerank_depth),
        "SIFT_RERANK_TIMEOUT_MS": str(exp.rerank_timeout_ms),
        "SIFT_CANDIDATES": str(exp.candidates), "SIFT_BM25": "true",
        "SIFT_PORT": str(exp.port), "SIFT_HOST": "127.0.0.1", "SIFT_LOG_JSON": "true",
        "SIFT_ARTIFACTS_DIR": str(store_root),
    }  # fmt: skip
    base = f"http://127.0.0.1:{exp.port}"
    _port_free(exp.port)
    log_file = (out / "server.log").open("wb")
    proc = subprocess.Popen(
        [sys.executable, "-m", "sift", "serve"], env=env, stdout=log_file, stderr=log_file
    )
    rows: list[dict[str, Any]] = []
    try:
        _wait_ready(base, proc, exp.ready_timeout_s, instance)
        asyncio.run(_load(base, queries[:200], exp, rps=min(exp.rps), seed=0))  # warm-up
        for rps in exp.rps:
            for rep in range(exp.repetitions):
                log.info("e2e.load", rps=rps, rep=rep)
                got = asyncio.run(_load(base, queries, exp, rps, seed=exp.seed + rep))
                _check_ours(base, proc, instance)  # before and after: the same server served it
                rows.extend({"rps": rps, "rep": rep, **r} for r in got)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()
    df = pd.DataFrame(rows)
    df.to_parquet(out / "requests.parquet", index=False)
    summary = []
    for key, g in df.groupby(["rps", "rep"]):
        g_rps, g_rep = key
        ok = g[g.status == 200]  # noqa: PLR2004
        row: dict[str, Any] = {"rps": g_rps, "rep": g_rep, "sent": len(g), "ok": len(ok),
                               "errors": int((g.status != 200).sum()),  # noqa: PLR2004
                               "degraded": int((ok.get("degraded", pd.Series(dtype=str))
                                                .fillna("") != "").sum())}  # fmt: skip
        for col in ["latency_ms", *[c for c in ok.columns if c.startswith("stage_")]]:
            vals = ok[col].dropna() if col in ok else pd.Series(dtype=float)
            # always emitted (NaN without successes) so every summary has the same columns
            p = np.percentile(vals, [50, 95, 99]) if len(vals) else [np.nan] * 3
            row |= {f"{col}_p50": p[0], f"{col}_p95": p[1], f"{col}_p99": p[2]}
        summary.append(row)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    write_json(out / "offline.json", offline)
    return out
