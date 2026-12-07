"""Scoring backends: turn groups of (query, documents) into relevance scores.

A backend is synchronous and runs on the engine's single worker thread; the engine owns
concurrency. Each optimisation toggle in ``EngineOptions`` changes *how* the same token sequences
are scored, never *which* tokens, so quality differences between rows are numerical only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

import torch

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

    from sift.serving.options import EngineOptions

Group = tuple[str, Sequence[str]]


class ScoringBackend(Protocol):
    """Scores every document of every group."""

    name: str

    def score_groups(self, groups: Sequence[Group], opts: EngineOptions) -> list[list[float]]:
        """One score list per group, aligned with the group's documents."""
        ...


def _order(lengths: Sequence[int], *, sort: bool) -> list[int]:
    idx = list(range(len(lengths)))
    return sorted(idx, key=lambda i: lengths[i]) if sort else idx


def _chunks(seq: Sequence[int], size: int) -> list[Sequence[int]]:
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def _scatter(groups: Sequence[Group], flat: Sequence[float]) -> list[list[float]]:
    out: list[list[float]] = []
    pos = 0
    for _, docs in groups:
        out.append(list(flat[pos : pos + len(docs)]))
        pos += len(docs)
    return out


def _to_list(scores: torch.Tensor, *, per_item_sync: bool) -> list[float]:
    """Per-item ``.item()`` (one device sync each, the naive path) or one bulk copy."""
    if per_item_sync:
        return [float(s.item()) for s in scores]
    return [float(x) for x in scores.float().cpu().tolist()]


class CrossEncoderBackend:
    """BERT-style cross-encoder (``[CLS] q [SEP] d [SEP]`` → one logit)."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        *,
        device: str,
        max_length: int = 256,
        name: str = "cross-encoder",
    ) -> None:
        self._model = model.eval().to(device)
        self._tok = tokenizer
        self._device = device
        self._max_length = max_length
        self.name = name

    def _encode(self, pairs: Sequence[tuple[str, str]], *, batched: bool) -> Any:  # noqa: ANN401
        if batched:
            return self._tok(
                [q for q, _ in pairs],
                [d for _, d in pairs],
                padding=True,
                truncation="only_second",
                max_length=self._max_length,
                return_tensors="pt",
            )
        singles = [
            self._tok(q, d, truncation="only_second", max_length=self._max_length) for q, d in pairs
        ]
        return self._tok.pad(singles, return_tensors="pt")

    def _logits(self, enc: Any) -> torch.Tensor:  # noqa: ANN401 - tokenizer BatchEncoding
        enc = {k: v.to(self._device) for k, v in enc.items()}
        return self._model(**enc).logits[:, 0]

    @torch.inference_mode()
    def score_groups(self, groups: Sequence[Group], opts: EngineOptions) -> list[list[float]]:
        """Flatten groups into pairs, score in forward batches, scatter back."""
        pairs = [(q, d) for q, docs in groups for d in docs]
        order = _order([len(q) + len(d) for q, d in pairs], sort=opts.length_buckets)
        flat = [0.0] * len(pairs)
        for chunk in _chunks(order, opts.forward_batch):
            enc = self._encode([pairs[i] for i in chunk], batched=opts.batch_tokenize)
            logits = self._logits(enc)
            for i, s in zip(chunk, _to_list(logits, per_item_sync=opts.forward_batch == 1),
                            strict=True):  # fmt: skip
                flat[i] = s
        return _scatter(groups, flat)


# Prompt from the Qwen3-Reranker model card; the query precedes the document so the
# query part is a shared prefix across that query's candidates.
QWEN_SYSTEM = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PRODUCT_INSTRUCTION = "Given a shopping query, judge whether the product matches the query"


class YesNoLlmBackend:
    """Decoder-only reranker scored by P("yes") at the answer position (Qwen3-Reranker).

    Token sequence for every mode: ``ids(system + head(q)) + ids(doc)[:max_doc] + ids(suffix)``,
    where ``head(q)`` ends with ``"<Document>: "``. Tokenising the segments separately makes the
    query part an exact shared prefix, so prefix-KV reuse scores the very same sequences.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        *,
        device: str,
        max_doc_tokens: int = 256,
        instruction: str = PRODUCT_INSTRUCTION,
        name: str = "qwen3-reranker",
    ) -> None:
        self._model = model.eval().to(device)
        self._tok = tokenizer
        self._device = device
        self._max_doc = max_doc_tokens
        self._instruction = instruction
        self.name = name
        self._suffix = tokenizer(QWEN_SUFFIX, add_special_tokens=False)["input_ids"]
        self._yes = tokenizer.convert_tokens_to_ids("yes")
        self._no = tokenizer.convert_tokens_to_ids("no")
        self._pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def head(self, query: str) -> str:
        """System prompt plus instruction and query, up to the document slot."""
        return f"{QWEN_SYSTEM}<Instruct>: {self._instruction}\n<Query>: {query}\n<Document>: "

    def _ids(self, texts: Sequence[str], *, batched: bool, limit: int | None) -> list[list[int]]:
        if not texts:
            return []
        kw: dict[str, Any] = {"add_special_tokens": False}
        if limit is not None:
            kw |= {"truncation": True, "max_length": limit}
        if batched:
            return [list(x) for x in self._tok(list(texts), **kw)["input_ids"]]
        return [list(self._tok(t, **kw)["input_ids"]) for t in texts]

    def sequences(
        self, groups: Sequence[Group], *, batched: bool
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Per pair: (prefix ids, document+suffix ids)."""
        heads = self._ids([self.head(q) for q, _ in groups], batched=batched, limit=None)
        prefixes: list[list[int]] = []
        tails: list[list[int]] = []
        for (_, docs), head in zip(groups, heads, strict=True):
            for doc_ids in self._ids(docs, batched=batched, limit=self._max_doc):
                prefixes.append(head)
                tails.append(doc_ids + self._suffix)
        return prefixes, tails

    def _yes_no(self, hidden: torch.Tensor) -> torch.Tensor:
        """P(yes) from the last hidden state using only the yes/no rows of the LM head."""
        weight = self._model.get_output_embeddings().weight[[self._no, self._yes]]
        logits = hidden @ weight.T
        return torch.softmax(logits.float(), dim=-1)[:, 1]

    def _left_pad(self, seqs: Sequence[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), self._pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for row, s in enumerate(seqs):
            ids[row, width - len(s) :] = torch.tensor(s)
            mask[row, width - len(s) :] = 1
        return ids.to(self._device), mask.to(self._device)

    def _score_full(self, seqs: Sequence[list[int]], opts: EngineOptions) -> list[float]:
        ids, mask = self._left_pad(seqs)
        if not opts.single_forward:
            out = self._model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=1,
                do_sample=False,
                output_logits=True,
                return_dict_in_generate=True,
                pad_token_id=self._pad,
            )
            logits = out.logits[0][:, [self._no, self._yes]]
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        else:
            positions = (mask.cumsum(-1) - 1).clamp(min=0)
            hidden = self._model.model(
                input_ids=ids, attention_mask=mask, position_ids=positions
            ).last_hidden_state[:, -1]
            probs = self._yes_no(hidden)
        return _to_list(probs, per_item_sync=opts.forward_batch == 1)

    @torch.inference_mode()
    def score_groups(self, groups: Sequence[Group], opts: EngineOptions) -> list[list[float]]:
        """Score every pair; with ``prefix_kv`` each group shares one prefix computation."""
        if opts.prefix_kv:
            return [self._score_prefix_group(q, docs, opts) for q, docs in groups]
        prefixes, tails = self.sequences(groups, batched=opts.batch_tokenize)
        seqs = [p + t for p, t in zip(prefixes, tails, strict=True)]
        order = _order([len(s) for s in seqs], sort=opts.length_buckets)
        flat = [0.0] * len(seqs)
        for chunk in _chunks(order, opts.forward_batch):
            for i, s in zip(chunk, self._score_full([seqs[i] for i in chunk], opts),
                            strict=True):  # fmt: skip
                flat[i] = s
        return _scatter(groups, flat)

    def _score_prefix_group(self, query: str, docs: Sequence[str],
                            opts: EngineOptions) -> list[float]:  # fmt: skip
        if not docs:
            return []
        prefixes, tails = self.sequences([(query, docs)], batched=opts.batch_tokenize)
        prefix = torch.tensor([prefixes[0]], device=self._device)
        p_len = prefix.shape[1]
        base = self._model.model(input_ids=prefix, use_cache=True).cache
        layers = [(layer.keys, layer.values) for layer in base.layers]
        order = _order([len(t) for t in tails], sort=opts.length_buckets)
        flat = [0.0] * len(tails)
        for chunk in _chunks(order, opts.forward_batch):
            batch = [tails[i] for i in chunk]
            n = len(batch)
            width = max(len(t) for t in batch)
            ids = torch.full((n, width), self._pad, dtype=torch.long)
            tail_mask = torch.zeros((n, width), dtype=torch.long)
            for row, t in enumerate(batch):
                ids[row, : len(t)] = torch.tensor(t)
                tail_mask[row, : len(t)] = 1
            ids = ids.to(self._device)
            mask = torch.cat([torch.ones((n, p_len), dtype=torch.long), tail_mask], dim=1).to(
                self._device
            )
            cache = _expanded_cache(layers, n)
            positions = (torch.arange(width, device=self._device) + p_len).expand(n, width)
            hidden = self._model.model(
                input_ids=ids, attention_mask=mask, cache=cache,
                position_ids=positions, use_cache=True,
            ).last_hidden_state  # fmt: skip
            last = torch.tensor([len(t) - 1 for t in batch], device=self._device)
            probs = self._yes_no(hidden[torch.arange(n, device=self._device), last])
            for i, s in zip(chunk, _to_list(probs, per_item_sync=opts.forward_batch == 1),
                            strict=True):  # fmt: skip
                flat[i] = s
        return flat


def _expanded_cache(layers: Sequence[tuple[torch.Tensor, torch.Tensor]], n: int) -> Any:  # noqa: ANN401
    """A fresh cache with the prefix keys/values repeated for ``n`` rows (expand: no copy)."""
    from transformers import DynamicCache  # noqa: PLC0415

    data = [(k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in layers]
    return DynamicCache(ddp_cache_data=data)


ScoreFn = Callable[[Sequence[Group], "EngineOptions"], list[list[float]]]
