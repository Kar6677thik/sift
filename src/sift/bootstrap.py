"""Composition root: the only module that constructs concrete adapters (ADR-0001)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sift.adapters.artifact_store import FileArtifactStore
from sift.adapters.bm25 import Bm25Retriever
from sift.adapters.cross_encoder import CrossEncoderScorer
from sift.adapters.esci import PreparedDataset
from sift.adapters.faiss_index import FaissIndex, IndexSpec
from sift.adapters.st_encoder import BGE_QUERY_PREFIX, SentenceTransformerEncoder

if TYPE_CHECKING:
    from sift.adapters.llm_summariser import LlmSummariser
from sift.serving.backends import CrossEncoderBackend, ScoringBackend, YesNoLlmBackend

if TYPE_CHECKING:
    from pathlib import Path
from typing import TYPE_CHECKING, Any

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

    from sift.config import Settings  # noqa: PLC0415
    from sift.serving.onnx_backend import (  # noqa: PLC0415
        OnnxCrossEncoderBackend,
        export,
        quantize_int8,
    )

    cache = Settings().artifacts_dir / "onnx"
    cache.mkdir(parents=True, exist_ok=True)
    fp32 = cache / (model.replace("/", "--") + ".onnx")
    if not fp32.is_file():
        export(AutoModelForSequenceClassification.from_pretrained(model), tok, fp32)
    path = fp32
    if dtype == "int8":
        path = fp32.with_suffix(".int8.onnx")
        if not path.is_file():
            quantize_int8(fp32, path)
    return OnnxCrossEncoderBackend(path, tok, max_length=max_length, name=f"{model}-onnx-{dtype}")


def summariser(model: str) -> LlmSummariser:
    """The offline LLM summariser (FP16 on a GPU)."""
    from sift.adapters.llm_summariser import LlmSummariser  # noqa: PLC0415

    dev = _device()
    return LlmSummariser(model, device=dev, fp16=dev == "cuda")
