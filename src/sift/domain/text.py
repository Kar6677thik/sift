"""Product text normalisation (pure).

ESCI descriptions and bullet points contain HTML fragments, entities and irregular whitespace.
Rankers see one normalised document per item so every experiment uses identical inputs.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")
FIELD_SEPARATOR = " | "


def clean(raw: str | None) -> str:
    """Strip tags, decode entities, collapse whitespace; ``None`` becomes ``""``."""
    if not raw:
        return ""
    text = html.unescape(_TAG.sub(" ", raw))
    return _SPACE.sub(" ", text).strip()


@dataclass(frozen=True, slots=True)
class ProductFields:
    """Cleaned catalogue fields of one product."""

    title: str
    brand: str
    color: str
    bullets: str
    description: str

    @classmethod
    def from_raw(
        cls,
        *,
        title: str | None,
        brand: str | None,
        color: str | None,
        bullets: str | None,
        description: str | None,
    ) -> ProductFields:
        """Clean every raw field."""
        return cls(clean(title), clean(brand), clean(color), clean(bullets), clean(description))

    def document(self) -> str:
        """The full text rankers and the item tower see: non-empty fields in a fixed order."""
        parts = [self.title, self.brand, self.color, self.bullets, self.description]
        return FIELD_SEPARATOR.join(p for p in parts if p)
