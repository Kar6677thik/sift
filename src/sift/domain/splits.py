"""Deterministic dev split carved from the official train split."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from sift.domain.errors import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Iterable


def _bucket(query_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{query_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def choose_dev(query_ids: Iterable[str], size: int, *, seed: int) -> frozenset[str]:
    """Pick ``size`` query ids by a seeded hash: stable under reordering and reruns."""
    ids = sorted(set(query_ids))
    if not 0 < size < len(ids):
        msg = f"dev size must be in (0, {len(ids)}), got {size}"
        raise InvalidInputError(msg)
    return frozenset(sorted(ids, key=lambda q: _bucket(q, seed))[:size])
