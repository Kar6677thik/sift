"""Command-line entrypoint: parses options, calls a use case, prints the outcome."""

from __future__ import annotations

import platform
from pathlib import Path

import structlog
import typer

from sift import __version__
from sift.config import Settings
from sift.logging import configure_logging

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Sift search stack.")
log = structlog.get_logger()


@app.callback()
def _root() -> None:
    settings = Settings()
    configure_logging(json=settings.log_json, level=settings.log_level)


@app.command()
def version() -> None:
    """Print the package version and Python runtime."""
    log.info("sift.version", version=__version__, python=platform.python_version())


@app.command()
def prepare(
    raw_dir: Path = typer.Option(Path("data/esci"), help="Directory with the ESCI parquet files"),
    dev_size: int = typer.Option(1000, help="Train queries moved to the dev split"),
    seed: int = typer.Option(1234),
) -> None:
    """Clean ESCI and write the versioned dataset artifact; prints its digest."""
    from sift.adapters.esci import prepare as run  # noqa: PLC0415 - heavy imports on demand
    from sift.bootstrap import artifact_store  # noqa: PLC0415

    store = artifact_store(Settings().artifacts_dir)
    digest = run(raw_dir, store, dev_size=dev_size, seed=seed)
    log.info("dataset.ready", digest=digest)
    typer.echo(digest)


@app.command()
def retrieval(
    config: Path = typer.Argument(..., exists=True, help="experiments/<name>.yaml"),
    dataset: str = typer.Option(..., help="Dataset artifact digest from `sift prepare`"),
    results: Path = typer.Option(Path("results")),
) -> None:
    """Run a retrieval experiment and write raw results."""
    from sift.entrypoints.experiments.config import (  # noqa: PLC0415
        RetrievalExperiment,
        load_yaml,
    )
    from sift.entrypoints.experiments.retrieval import run_experiment  # noqa: PLC0415

    raw = load_yaml(config)
    exp = RetrievalExperiment.model_validate(raw)
    out = run_experiment(
        exp,
        dataset_digest=dataset,
        store_root=Settings().artifacts_dir,
        results_root=results,
        raw_config=raw,
    )
    typer.echo(str(out))


@app.command()
def train(
    config: Path = typer.Argument(..., exists=True, help="experiments/<name>.yaml"),
    dataset: str = typer.Option(..., help="Dataset artifact digest from `sift prepare`"),
    results: Path = typer.Option(Path("results")),
) -> None:
    """Run the negative-strategy training ablation and evaluate every model."""
    from sift.entrypoints.experiments.config import (  # noqa: PLC0415
        TrainingExperiment,
        load_yaml,
    )
    from sift.entrypoints.experiments.training import run_training  # noqa: PLC0415

    raw = load_yaml(config)
    out = run_training(
        TrainingExperiment.model_validate(raw),
        dataset_digest=dataset,
        store_root=Settings().artifacts_dir,
        results_root=results,
        raw_config=raw,
    )
    typer.echo(str(out))


@app.command()
def ann(
    config: Path = typer.Argument(..., exists=True, help="experiments/<name>.yaml"),
    dataset: str = typer.Option(..., help="Dataset artifact digest from `sift prepare`"),
    results: Path = typer.Option(Path("results")),
) -> None:
    """Sweep ANN indexes: recall vs QPS, latency, build time and memory."""
    from sift.entrypoints.experiments.ann import run_ann  # noqa: PLC0415
    from sift.entrypoints.experiments.config import AnnExperiment, load_yaml  # noqa: PLC0415

    raw = load_yaml(config)
    out = run_ann(
        AnnExperiment.model_validate(raw),
        dataset_digest=dataset,
        store_root=Settings().artifacts_dir,
        results_root=results,
        raw_config=raw,
    )
    typer.echo(str(out))


@app.command()
def serving(
    config: Path = typer.Argument(..., exists=True, help="experiments/<name>.yaml"),
    dataset: str = typer.Option(..., help="Dataset artifact digest from `sift prepare`"),
    results: Path = typer.Option(Path("results")),
) -> None:
    """Run a reranker serving ablation (throughput, latency, GC pauses, quality)."""
    from sift.entrypoints.experiments.config import ServingExperiment, load_yaml  # noqa: PLC0415
    from sift.entrypoints.experiments.serving import run_serving  # noqa: PLC0415

    raw = load_yaml(config)
    out = run_serving(
        ServingExperiment.model_validate(raw),
        dataset_digest=dataset,
        store_root=Settings().artifacts_dir,
        results_root=results,
        raw_config=raw,
    )
    typer.echo(str(out))


@app.command()
def index(
    dataset: str = typer.Option(..., help="Dataset artifact digest"),
    model: str = typer.Option("BAAI/bge-small-en-v1.5", help="Encoder (Hub id or local path)"),
    query_prefix: str = typer.Option("bge"),
    kind: str = typer.Option("hnsw", help="flat | hnsw | ivfpq"),
) -> None:
    """Offline item tower: embed the catalogue and store the ANN index (nightly rebuild)."""
    from sift import bootstrap  # noqa: PLC0415
    from sift.adapters.faiss_index import IndexSpec  # noqa: PLC0415

    store = bootstrap.artifact_store(Settings().artifacts_dir)
    digest, report = bootstrap.index_artifact(
        store, dataset, model=model, query_prefix=query_prefix, spec=IndexSpec(kind)
    )
    log.info("index.ready", digest=digest, items=report.items, embed_s=round(report.embed_s, 1),
             index_s=round(report.index_s, 1))  # fmt: skip
    typer.echo(digest)


@app.command()
def e2e(
    config: Path = typer.Argument(..., exists=True, help="experiments/<name>.yaml"),
    dataset: str = typer.Option(..., help="Dataset artifact digest"),
    results: Path = typer.Option(Path("results")),
) -> None:
    """End-to-end /search load test against a real server process."""
    from sift.entrypoints.experiments.config import E2eExperiment, load_yaml  # noqa: PLC0415
    from sift.entrypoints.experiments.e2e import run_e2e  # noqa: PLC0415

    raw = load_yaml(config)
    out = run_e2e(
        E2eExperiment.model_validate(raw),
        dataset_digest=dataset,
        store_root=Settings().artifacts_dir,
        results_root=results,
        raw_config=raw,
    )
    typer.echo(str(out))


@app.command()
def serve() -> None:
    """Run the search API (configuration from SIFT_* environment variables)."""
    import uvicorn  # noqa: PLC0415

    from sift import bootstrap  # noqa: PLC0415

    settings = Settings()
    uvicorn.run(bootstrap.search_app(settings), host=settings.host, port=settings.port,
                log_config=None, access_log=False)  # fmt: skip


def main() -> None:
    """Console-script entry point."""
    app()
