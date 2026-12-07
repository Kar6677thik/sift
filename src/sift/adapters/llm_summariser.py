"""Offline abstractive item summaries with a small instruction-tuned LLM (greedy decoding).

Runs once per catalogue version, like the item tower; the online reranker then reads the
summary instead of the full document.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from sift.domain.errors import DependencyUnavailableError

if TYPE_CHECKING:
    from collections.abc import Sequence

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = (
    "Summarise this product for a search engine in at most 25 words. Keep the brand, the "
    "product type and the key attributes (size, material, compatibility, quantity). Output only "
    "the summary.\n\nProduct: {doc}"
)
MAX_INPUT_CHARS = 1500
MAX_NEW_TOKENS = 48


def generation_settings(model: str, *, fp16: bool) -> dict[str, Any]:
    """Inputs that determine the summaries (greedy decoding is deterministic given these)."""
    return {"model": model, "prompt": PROMPT, "max_input_chars": MAX_INPUT_CHARS,
            "max_new_tokens": MAX_NEW_TOKENS, "fp16": fp16,
            "transformers": transformers.__version__}  # fmt: skip


class LlmSummariser:
    """Batched greedy summarisation; returns one summary per input document."""

    def __init__(self, model: str = DEFAULT_MODEL, *, device: str, fp16: bool,
                 batch_size: int = 64) -> None:  # fmt: skip
        dtype = torch.float16 if fp16 else torch.float32
        try:
            self._tok = AutoTokenizer.from_pretrained(model)
            self._model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).eval().to(device)
        except (OSError, ValueError, RuntimeError) as exc:
            msg = f"cannot load summariser {model!r}"
            raise DependencyUnavailableError(msg) from exc
        self._tok.padding_side = "left"
        self._device = device
        self._batch = batch_size
        self.seconds = 0.0

    def _prompt(self, doc: str) -> str:
        messages = [{"role": "user", "content": PROMPT.format(doc=doc[:MAX_INPUT_CHARS])}]
        text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return str(text)

    def summarise(self, docs: Sequence[str]) -> list[str]:
        """Summaries in input order (sorted by length internally to limit padding)."""
        try:
            return self._summarise(docs)
        except (RuntimeError, ValueError) as exc:  # e.g. CUDA OOM, bad generation config
            msg = "summary generation failed"
            raise DependencyUnavailableError(msg) from exc

    @torch.inference_mode()
    def _summarise(self, docs: Sequence[str]) -> list[str]:
        t0 = time.perf_counter()
        order = sorted(range(len(docs)), key=lambda i: len(docs[i]))
        out = [""] * len(docs)
        for start in range(0, len(order), self._batch):
            idx = order[start : start + self._batch]
            enc = self._tok([self._prompt(docs[i]) for i in idx], return_tensors="pt",
                            padding=True).to(self._device)  # fmt: skip
            gen = self._model.generate(
                **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                pad_token_id=self._tok.pad_token_id,
            )  # fmt: skip
            texts = self._tok.batch_decode(gen[:, enc["input_ids"].shape[1] :],
                                           skip_special_tokens=True)  # fmt: skip
            for i, t in zip(idx, texts, strict=True):
                out[i] = " ".join(t.replace("**", "").split())  # drop markdown bold
        self.seconds += time.perf_counter() - t0
        return out
