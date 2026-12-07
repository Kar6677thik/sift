"""Context compression: shorter item texts computed offline, so the reranker reads fewer tokens.

LinkedIn found that compressing documents beat pruning the model on the quality/throughput
trade-off. These are the cheap, deterministic compressors; the LLM summary is an adapter.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sift.domain.text import ProductFields

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
DEFAULT_WORDS = 48
DEFAULT_BULLETS = 2
BULLET_WORDS = 24
SEPARATOR = " | "


def full(fields: ProductFields) -> str:
    """No compression: the reference document."""
    return fields.document()


def title_only(fields: ProductFields) -> str:
    """Title alone (product titles on Amazon already pack brand, type and key attributes)."""
    return fields.title


def truncate(fields: ProductFields, words: int = DEFAULT_WORDS) -> str:
    """The first ``words`` words of the full document."""
    return " ".join(fields.document().split()[:words])


def extractive(
    fields: ProductFields, bullets: int = DEFAULT_BULLETS, bullet_words: int = BULLET_WORDS
) -> str:
    """Title, brand and colour plus the first sentences of the bullet points.

    Bullet points carry the attributes shoppers filter on (size, material, compatibility); the
    free-text description is dropped.
    """
    parts = [fields.title, fields.brand, fields.color]
    sentences = [s for s in _SENTENCE.split(fields.bullets) if s][:bullets]
    parts.extend(" ".join(s.split()[:bullet_words]) for s in sentences)
    return SEPARATOR.join(p for p in parts if p)


COMPRESSORS = {"full": full, "title": title_only, "truncate": truncate, "extractive": extractive}
