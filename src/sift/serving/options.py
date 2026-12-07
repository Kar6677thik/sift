"""Serving-engine toggles: one field per optimisation from the brief (design.md §3)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EngineOptions:
    """Every optimisation is off by default: the defaults are the naive baseline.

    - ``forward_batch``: pairs per forward pass (1 = per-pair scoring, one GPU sync per item)
    - ``batch_tokenize``: one tokenizer call per batch instead of one per pair
    - ``micro_batch``: merge pairs across concurrent requests within a time/size window
    - ``length_buckets``: sort pairs by length before cutting forward batches (less padding)
    - ``single_forward``: LLM only; read yes/no logits from one prefill instead of ``generate``
    - ``prefix_kv``: LLM only; encode the query prefix once, reuse its KV cache for N documents
    - ``gc_freeze``: ``gc.freeze()`` after warm-up so long-lived objects leave the GC's scan
    """

    forward_batch: int = 1
    batch_tokenize: bool = False
    micro_batch: bool = False
    max_batch_pairs: int = 256
    max_wait_ms: float = 5.0
    length_buckets: bool = False
    single_forward: bool = False
    prefix_kv: bool = False
    gc_freeze: bool = False
    queue_size: int = 1024

    def __post_init__(self) -> None:
        """Reject values that would silently change behaviour (a YAML typo reaches here)."""
        counts = (self.forward_batch, self.max_batch_pairs, self.queue_size)
        if any(isinstance(c, bool) or not isinstance(c, int) for c in counts):
            msg = "forward_batch, max_batch_pairs and queue_size must be integers"
            raise TypeError(msg)
        if self.forward_batch < 1 or self.max_batch_pairs < 1 or self.queue_size < 1:
            msg = "forward_batch, max_batch_pairs and queue_size must be >= 1"
            raise ValueError(msg)  # queue_size 0 would make asyncio.Queue unbounded
        if not math.isfinite(self.max_wait_ms) or self.max_wait_ms < 0:
            msg = "max_wait_ms must be finite and >= 0"
            raise ValueError(msg)
        if self.prefix_kv and not self.single_forward:
            # the prefix path always reads logits from one forward pass, so this row would be
            # the same scoring mode as single_forward + prefix_kv under a different label
            msg = "prefix_kv requires single_forward"
            raise ValueError(msg)

    def label(self) -> str:
        """Compact description for result rows."""
        on = [
            name
            for name, flag in (
                ("batch-tok", self.batch_tokenize),
                ("micro-batch", self.micro_batch),
                ("buckets", self.length_buckets),
                ("single-forward", self.single_forward),
                ("prefix-kv", self.prefix_kv),
                ("gc-freeze", self.gc_freeze),
            )
            if flag
        ]
        return f"fb{self.forward_batch}" + ("+" + "+".join(on) if on else "")
