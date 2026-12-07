"""Two-tower fine-tuning with sentence-transformers.

Loss: ``CachedMultipleNegativesRankingLoss`` (GradCache; Gao et al., 2021) so the number of
in-batch negatives (the batch size) is independent of GPU memory. Batches never contain the same
text twice (``NO_DUPLICATES``), otherwise a query's other positives would act as negatives.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.training_args import BatchSamplers

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class TrainSettings:
    """Hyper-parameters shared by every strategy in the ablation."""

    epochs: int = 1
    batch_size: int = 128
    mini_batch_size: int = 32
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    max_seq_length: int = 256
    fp16: bool = False


@dataclass(frozen=True, slots=True)
class Triple:
    """Texts for one example; ``negative`` is empty for in-batch-only training."""

    anchor: str
    positive: str
    negative: str


def fine_tune(
    base_model: str,
    triples: Sequence[Triple],
    out_dir: Path,
    *,
    settings: TrainSettings,
    seed: int,
    device: str,
) -> float:
    """Train and save the model to ``out_dir``; returns wall-clock training seconds."""
    model = SentenceTransformer(base_model, device=device)
    model.max_seq_length = settings.max_seq_length
    columns: dict[str, list[str]] = {
        "anchor": [t.anchor for t in triples],
        "positive": [t.positive for t in triples],
    }
    if all(t.negative for t in triples):
        columns["negative"] = [t.negative for t in triples]
    data = Dataset.from_dict(columns)
    loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=settings.mini_batch_size)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=settings.epochs,
        per_device_train_batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        warmup_ratio=settings.warmup_ratio,
        fp16=settings.fp16,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        seed=seed,
        data_seed=seed,
        save_strategy="no",
        logging_steps=50,
        report_to="none",
        disable_tqdm=True,
    )
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=loss)
    t0 = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - t0
    model.save(str(out_dir / "model"))
    return seconds
