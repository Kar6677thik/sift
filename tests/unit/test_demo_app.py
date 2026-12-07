from pathlib import Path

import httpx

from sift.bootstrap import search_app
from sift.config import Settings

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
