import json
from pathlib import Path

import httpx
import pytest

from sift import bootstrap
from sift.adapters.artifact_store import FileArtifactStore
from sift.bootstrap import search_app
from sift.config import Settings
from sift.domain.errors import ArtifactError

ROOT = Path(__file__).resolve().parents[2]


async def test_demo_app_serves_search_without_models() -> None:
    settings = Settings(demo=True, demo_catalogue=ROOT / "deploy/demo/catalogue.csv")
    app = search_app(settings)
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://t") as c,
    ):
        r = await c.get("/search", params={"q": "coffee mug", "k": 3, "hybrid": "true"})
        assert r.status_code == 200
        titles = [h["title"] for h in r.json()["results"]]
        assert any("mug" in t.lower() for t in titles)
        assert (await c.get("/readyz")).status_code == 200


class _Dataset:
    def catalogue(self) -> object:
        from tests.unit.test_search import CAT  # noqa: PLC0415

        return CAT


def _broken_backend(*_: object, **__: object) -> object:
    msg = "weights missing"
    raise OSError(msg)


async def test_bm25_only_service_degrades_when_the_reranker_cannot_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bootstrap, "dataset", lambda _store, _digest: _Dataset())
    monkeypatch.setattr(bootstrap, "serving_backend", _broken_backend)
    settings = Settings(dataset="d", index=None, bm25=True, artifacts_dir=tmp_path)
    app = search_app(settings)
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://t") as c,
    ):
        assert (await c.get("/readyz")).status_code == 200
        r = await c.get("/search", params={"q": "running shoe", "k": 2})
        assert r.status_code == 200
        assert r.json()["degraded"] == ["dense", "rerank"]
        assert r.json()["results"][0]["item_id"] == "red-shoe"
        assert (await c.post("/rerank", json={"query": "q", "documents": ["a"]})).status_code == 503


def test_index_for_another_dataset_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bootstrap, "dataset", lambda _store, _digest: _Dataset())
    store = FileArtifactStore(tmp_path)
    with store.create("index", {}) as art:
        (art.dir / "meta.json").write_text(json.dumps({"dataset": "other"}), encoding="utf-8")
        (art.dir / "index.faiss").write_bytes(b"x")
    settings = Settings(dataset="d", index=art.digest, artifacts_dir=tmp_path)
    with pytest.raises(ArtifactError, match="built for dataset other"):
        search_app(settings)
