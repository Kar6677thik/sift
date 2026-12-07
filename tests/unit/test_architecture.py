"""Layer rule from ADR-0001: inner layers never import outer ones."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "sift"
OUTER: dict[str, set[str]] = {
    "domain": {"application", "adapters", "serving", "entrypoints", "bootstrap"},
    "application": {"adapters", "serving", "entrypoints", "bootstrap"},
    "adapters": {"entrypoints", "bootstrap"},
    "serving": {"entrypoints", "bootstrap"},
}
FRAMEWORKS = {"fastapi", "torch", "transformers", "faiss", "httpx", "uvicorn", "asyncio"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("layer", sorted(OUTER))
def test_layer_does_not_import_outer_layers(layer: str) -> None:
    for path in (SRC / layer).rglob("*.py"):
        for name in _imports(path):
            parts = name.split(".")
            if parts[0] == "sift" and len(parts) > 1:
                assert parts[1] not in OUTER[layer], f"{path.name} imports {name}"


def test_domain_has_no_io_frameworks() -> None:
    for path in (SRC / "domain").rglob("*.py"):
        for name in _imports(path):
            assert name.split(".")[0] not in FRAMEWORKS, f"{path.name} imports {name}"
