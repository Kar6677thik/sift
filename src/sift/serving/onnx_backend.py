"""ONNX Runtime cross-encoder (FP32 or dynamically quantised INT8) for CPU serving.

Dynamic quantisation stores weights as int8 and quantises activations on the fly per batch;
on CPUs with VNNI/AVX-512 the int8 GEMMs are faster than FP32 (Jacob et al., 2018).
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from sift.serving.backends import CrossEncoderBackend

if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers import PreTrainedModel, PreTrainedTokenizerBase

OPSET = 17
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


def onnx_cache_key(model: str, config_json: str) -> str:
    """Readable slug plus a digest of everything that shapes the exported graph.

    The slug alone collides (``a/b--c`` vs ``a--b/c``) and survives a changed checkpoint.
    """
    import transformers  # noqa: PLC0415

    parts = (model, config_json, transformers.__version__, torch.__version__, str(OPSET))
    digest = hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]
    return f"{model.replace('/', '--')}.{digest}"


def publish_atomically(dst: Path, write: Callable[[Path], object]) -> None:
    """Write to a sibling temp file and rename, so a crash never leaves a truncated model.

    The temp name is unique per call, so concurrent cache misses never share a partial file.
    """
    fd, name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.stem}.", suffix=dst.suffix)
    os.close(fd)
    tmp = dst.with_name(Path(name).name)
    try:
        write(tmp)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


class _ByName(torch.nn.Module):
    """Binds positional graph inputs to the model's keyword arguments.

    Positional binding would feed ``token_type_ids`` as ``attention_mask`` whenever a
    tokenizer emits the former without the latter.
    """

    def __init__(self, model: PreTrainedModel, names: list[str]) -> None:
        super().__init__()
        self.model = model
        self.names = names

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.model(**dict(zip(self.names, inputs, strict=True))).logits


def export(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, path: Path) -> None:
    """Export a sequence-classification model with dynamic batch and sequence axes."""
    model = model.eval().to("cpu")
    sample = tokenizer(["a query"], ["a document"], return_tensors="pt")
    # Only what this tokenizer emits: RoBERTa-style models have no token_type_ids.
    names = [name for name in INPUTS if name in sample]
    args = tuple(sample[name] for name in names)
    axes = {name: {0: "batch", 1: "sequence"} for name in names} | {"logits": {0: "batch"}}
    # The TorchScript exporter is deprecated but still shipped; the torch.export-based one needs
    # the extra ``onnxscript`` dependency for no benefit on a static BERT graph.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # also TracerWarnings from shape checks while tracing
        torch.onnx.export(
            _ByName(model, names).eval(), args, str(path),
            input_names=names, output_names=["logits"],
            dynamic_axes=axes, opset_version=OPSET, dynamo=False,
        )  # fmt: skip


def quantize_int8(src: Path, dst: Path) -> None:
    """Dynamic int8 quantisation of every MatMul/Gemm weight."""
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)


class OnnxCrossEncoderBackend(CrossEncoderBackend):
    """Same tokenisation and batching as the torch backend; ONNX Runtime does the forward."""

    def __init__(
        self,
        path: Path,
        tokenizer: PreTrainedTokenizerBase,
        *,
        max_length: int = 256,
        threads: int | None = None,
        name: str = "onnx-cross-encoder",
    ) -> None:
        opts = ort.SessionOptions()
        if threads is not None:
            opts.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._inputs = [i.name for i in self._session.get_inputs()]
        self._tok = tokenizer
        self._device = "cpu"
        self._max_length = max_length
        self.name = name

    def _logits(self, enc: Any) -> torch.Tensor:  # noqa: ANN401 - tokenizer BatchEncoding
        feed = {name: np.asarray(enc[name], dtype=np.int64) for name in self._inputs}
        (logits,) = self._session.run(["logits"], feed)
        return torch.from_numpy(np.asarray(logits)[:, 0])
