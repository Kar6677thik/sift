"""ESCI (Shopping Queries Dataset) ingestion: raw parquet to a versioned, cleaned artifact."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from sift.adapters.artifact_store import FileArtifactStore, file_sha256
from sift.application.dataset import Catalogue, QuerySet
from sift.domain.errors import ArtifactError
from sift.domain.model import EsciLabel, Judgement
from sift.domain.splits import choose_dev
from sift.domain.text import ProductFields

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

EXAMPLES = "shopping_queries_dataset_examples.parquet"
PRODUCTS = "shopping_queries_dataset_products.parquet"
LOCALE = "us"
KIND = "dataset"
SPLITS = ("train", "dev", "test")


def prepare(raw_dir: Path, store: FileArtifactStore, *, dev_size: int, seed: int) -> str:
    """Build the cleaned US / reduced-version dataset artifact and return its digest."""
    examples = pd.read_parquet(
        raw_dir / EXAMPLES,
        columns=["query_id", "query", "product_id", "product_locale", "esci_label",
                 "small_version", "split"],
    )  # fmt: skip
    ex = examples[(examples.product_locale == LOCALE) & (examples.small_version == 1)].copy()
    ex["query_id"] = ex["query_id"].astype(str)
    dev = choose_dev(ex.loc[ex.split == "train", "query_id"].unique(), dev_size, seed=seed)
    ex.loc[ex.query_id.isin(dev), "split"] = "dev"
    wanted = pa.array(sorted(ex.product_id.unique()))
    table = pq.read_table(raw_dir / PRODUCTS, filters=[("product_locale", "=", LOCALE)])
    table = table.filter(pc.is_in(table["product_id"], value_set=wanted))
    products = table.to_pandas()
    missing = len(wanted) - products.product_id.nunique()
    items = _items(products.drop_duplicates("product_id").sort_values("product_id"))
    queries = (
        ex[["query_id", "query", "split"]].drop_duplicates("query_id")
        .rename(columns={"query": "text"}).sort_values("query_id")
    )  # fmt: skip
    qrels = (
        ex[["query_id", "product_id", "esci_label"]]
        .rename(columns={"product_id": "item_id", "esci_label": "label"})
        .sort_values(["query_id", "item_id"])
    )
    inputs = {
        "source": "amazon-science/esci-data",
        "raw_sha256": {n: file_sha256(raw_dir / n) for n in (EXAMPLES, PRODUCTS)},
        "locale": LOCALE,
        "version": "small_version == 1",
        "dev_size": dev_size,
        "seed": seed,
        "products_missing_from_catalogue": int(missing),
        "counts": {s: int((queries.split == s).sum()) for s in SPLITS} | {"items": len(items)},
    }
    with store.create(KIND, inputs) as art:
        items.to_parquet(art.dir / "items.parquet", index=False)
        queries.to_parquet(art.dir / "queries.parquet", index=False)
        qrels.to_parquet(art.dir / "qrels.parquet", index=False)
    return art.digest


def _str(value: object) -> str | None:
    return value if isinstance(value, str) else None  # pandas stores missing text as NaN


def _items(products: pd.DataFrame) -> pd.DataFrame:
    rows: list[Mapping[str, Any]] = []
    for r in products.itertuples(index=False):
        f = ProductFields.from_raw(
            title=_str(r.product_title), brand=_str(r.product_brand),
            color=_str(r.product_color), bullets=_str(r.product_bullet_point),
            description=_str(r.product_description),
        )  # fmt: skip
        rows.append({
            "item_id": r.product_id, "title": f.title, "brand": f.brand, "color": f.color,
            "bullets": f.bullets, "description": f.description, "text": f.document(),
        })  # fmt: skip
    return pd.DataFrame(rows)


class PreparedDataset:
    """Read access to a prepared dataset artifact."""

    def __init__(self, directory: Path) -> None:
        if not (directory / "items.parquet").is_file():
            msg = f"{directory} is not a prepared dataset"
            raise ArtifactError(msg)
        self.dir = directory

    def items_frame(self) -> pd.DataFrame:
        """All item fields (used by text compressors)."""
        return pd.read_parquet(self.dir / "items.parquet")

    def fields(self, item_ids: set[str]) -> dict[str, ProductFields]:
        """Cleaned fields of the given items (inputs to the text compressors)."""
        df = self.items_frame()
        df = df[df.item_id.isin(item_ids)]
        cols = ["item_id", "title", "brand", "color", "bullets", "description"]
        return {
            str(r[0]): ProductFields(*(str(x) for x in r[1:]))
            for r in df[cols].itertuples(index=False, name=None)
        }

    def catalogue(self) -> Catalogue:
        """Items in id order; row position is the index id."""
        df = pd.read_parquet(self.dir / "items.parquet", columns=["item_id", "title", "text"])
        return Catalogue(ids=df.item_id.tolist(), titles=df.title.tolist(), texts=df.text.tolist())

    def queries(self, split: str, limit: int | None = None) -> QuerySet:
        """Queries of one split (optionally the first ``limit`` by id) with their labels."""
        q = pd.read_parquet(self.dir / "queries.parquet")
        q = q[q.split == split]
        if limit is not None:
            q = q.head(limit)
        rel = pd.read_parquet(self.dir / "qrels.parquet")
        rel = rel[rel.query_id.isin(set(q.query_id))]
        judgements = [
            Judgement(a, b, EsciLabel(c))
            for a, b, c in zip(rel.query_id, rel.item_id, rel.label, strict=True)
        ]
        return QuerySet(ids=q.query_id.tolist(), texts=q.text.tolist(), judgements=judgements)
