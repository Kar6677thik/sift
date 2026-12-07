"""Tiny randomly initialised models and a local word-level tokenizer (no network)."""

from __future__ import annotations

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

WORDS = [
    "red",
    "blue",
    "green",
    "coffee",
    "mug",
    "shoe",
    "running",
    "lamp",
    "desk",
    "cheap",
    "large",
    "small",
    "for",
    "men",
    "women",
    "kids",
    "yes",
    "no",
    "system",
    "user",
    "assistant",
    "judge",
    "whether",
    "the",
    "document",
    "meets",
    "requirements",
    "based",
    "on",
    "query",
    "and",
    "instruct",
    "provided",
    "note",
    "that",
    "answer",
    "can",
    "only",
    "be",
    "given",
    "a",
    "shopping",
    "product",
    "matches",
    "think",
    "im_start",
    "im_end",
    "<",
    ">",
    "|",
    ":",
    "/",
    '"',
    ".",
    ",",
    "!",
    "?",
]


def tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for w in [*WORDS, "Document", "Query", "Instruct", "<", ">", "_"]:
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
        sep_token="[SEP]", model_input_names=["input_ids", "token_type_ids", "attention_mask"],
    )  # fmt: skip


def cross_encoder(vocab_size: int) -> BertForSequenceClassification:
    torch.manual_seed(0)
    cfg = BertConfig(
        vocab_size=vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=512,
    )  # fmt: skip
    cfg.num_labels = 1
    return BertForSequenceClassification(cfg).eval()


def qwen(vocab_size: int) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
        tie_word_embeddings=True,
    )  # fmt: skip
    return Qwen3ForCausalLM(cfg).eval()
