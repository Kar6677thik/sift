"""Composition root: the only module that constructs concrete adapters (ADR-0001)."""

from __future__ import annotations

import os
import shutil
from typing import TYPE_CHECKING, Any

from sift.adapters.artifact_store import FileArtifactStore
from sift.adapters.bm25 import Bm25Retriever
from sift.adapters.cross_encoder import CrossEncoderScorer
from sift.adapters.esci import PreparedDataset
from sift.adapters.faiss_index import FaissIndex, IndexSpec
from sift.adapters.st_encoder import BGE_QUERY_PREFIX, SentenceTransformerEncoder
from sift.serving.backends import CrossEncoderBackend, ScoringBackend, YesNoLlmBackend

if TYPE_CHECKING:
    from pathlib import Path

    from sift.adapters.llm_summariser import LlmSummariser

QUERY_PREFIXES = {"bge": BGE_QUERY_PREFIX, "": ""}


def _device() -> str:
    """``cuda`` when a GPU is visible, else ``cpu``."""
    import torch  # noqa: PLC0415 - keep torch off the import path of light commands

    return "cuda" if torch.cuda.is_available() else "cpu"


def device() -> str:
    """``cuda`` when a GPU is visible, else ``cpu``."""
    return _device()


def artifact_store(root: Path) -> FileArtifactStore:
    """The artifact store rooted at ``root``."""
    return FileArtifactStore(root)


def dataset(store: FileArtifactStore, digest: str) -> PreparedDataset:
    """A prepared dataset artifact (hash-verified)."""
    store.verify("dataset", digest)
    return PreparedDataset(store.path("dataset", digest))


def query_prefix(name: str) -> str:
    """Resolve a named instruction prefix (``bge``) or pass a literal one through."""
    return QUERY_PREFIXES.get(name, name)


def encoder(
    model: str, *, query_prefix: str, batch_size: int, fp16: bool = False
) -> SentenceTransformerEncoder:
    """A sentence-transformers two-tower encoder on the best available device."""
    dev = device()
    return SentenceTransformerEncoder.load(
        model,
        device=dev,
        query_prefix=QUERY_PREFIXES.get(query_prefix, query_prefix),
        batch_size=batch_size,
        fp16=fp16 and dev == "cuda",
    )


def bm25(documents: list[str]) -> Bm25Retriever:
    """A freshly built BM25 index."""
    return Bm25Retriever.build(documents)


def vector_index(spec: IndexSpec, dim: int) -> FaissIndex:
    """An empty FAISS index."""
    return FaissIndex.create(spec, dim)


def cross_encoder(
    model: str, *, batch_size: int, max_length: int, fp16: bool = False
) -> CrossEncoderScorer:
    """An offline cross-encoder scorer (FP16 only on a GPU)."""
    dev = device()
    return CrossEncoderScorer(
        model, device=dev, batch_size=batch_size, max_length=max_length, fp16=fp16 and dev == "cuda"
    )


def serving_backend(
    kind: str, model: str, *, dtype: str = "fp32", max_length: int = 256, device: str = "auto"
) -> ScoringBackend:
    """A reranker backend for the serving engine (``cross-encoder`` or ``yes-no-llm``)."""
    import torch  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    dev = "cpu" if device == "cpu" else _device()
    torch_dtype = torch.float16 if dtype == "fp16" and dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model)
    if kind == "cross-encoder":
        net = AutoModelForSequenceClassification.from_pretrained(model, dtype=torch_dtype)
        return CrossEncoderBackend(net, tok, device=dev, max_length=max_length, name=model)
    if kind == "onnx-cross-encoder":
        return _onnx_backend(model, tok, dtype=dtype, max_length=max_length)
    if kind == "yes-no-llm":
        tok.padding_side = "left"
        net = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype)
        return YesNoLlmBackend(net, tok, device=dev, max_doc_tokens=max_length, name=model)
    msg = f"unknown backend kind {kind!r}"
    raise ValueError(msg)


def _onnx_backend(model: str, tok: Any, *, dtype: str, max_length: int) -> ScoringBackend:  # noqa: ANN401
    """Export (once) and load an ONNX Runtime cross-encoder; ``int8`` adds dynamic quantisation."""
    from transformers import AutoModelForSequenceClassification  # noqa: PLC0415

    from sift.adapters.artifact_store import file_sha256  # noqa: PLC0415
    from sift.config import Settings  # noqa: PLC0415
    from sift.serving.onnx_backend import (  # noqa: PLC0415
        OnnxCrossEncoderBackend,
        export,
        onnx_cache_key,
        publish_atomically,
        quantize_int8,
    )

    cache = Settings().artifacts_dir / "onnx"
    cache.mkdir(parents=True, exist_ok=True)
    net = AutoModelForSequenceClassification.from_pretrained(model)
    fp32 = cache / f"{onnx_cache_key(model, net.config.to_json_string())}.onnx"
    if not fp32.is_file():
        publish_atomically(fp32, lambda tmp: export(net, tok, tmp))
    path = fp32
    if dtype == "int8":  # keyed by the fp32 bytes, so a re-export never pairs with a stale int8
        path = cache / f"{fp32.stem}.{file_sha256(fp32)[:16]}.int8.onnx"
        if not path.is_file():
            # Quantise a private snapshot and name the result by the snapshot's own digest, so a
            # concurrent fp32 re-publish cannot pair one graph's int8 with another's digest.
            snap = cache / f".{fp32.stem}.{os.getpid()}.snapshot.onnx"
            try:
                shutil.copyfile(fp32, snap)
                path = cache / f"{fp32.stem}.{file_sha256(snap)[:16]}.int8.onnx"
                if not path.is_file():
                    publish_atomically(path, lambda tmp: quantize_int8(snap, tmp))
            finally:
                snap.unlink(missing_ok=True)
    return OnnxCrossEncoderBackend(path, tok, max_length=max_length, name=f"{model}-onnx-{dtype}")


def summariser(model: str) -> LlmSummariser:
    """The offline LLM summariser (FP16 on a GPU)."""
    from sift.adapters.llm_summariser import LlmSummariser  # noqa: PLC0415

    dev = _device()
    return LlmSummariser(model, device=dev, fp16=dev == "cuda")


def summariser_settings(model: str) -> dict[str, Any]:
    """Everything that shapes a summary, without loading the model (the summary cache key)."""
    from sift.adapters.llm_summariser import generation_settings  # noqa: PLC0415

    return generation_settings(model, fp16=_device() == "cuda")
