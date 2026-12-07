"""Command-line entrypoint: parses options, calls a use case, prints the outcome."""

from __future__ import annotations

import platform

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


def main() -> None:
    """Console-script entry point."""
    app()
