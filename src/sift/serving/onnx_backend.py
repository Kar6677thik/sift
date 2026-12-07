"""ONNX Runtime cross-encoder (FP32 or dynamically quantised INT8) for CPU serving.

Dynamic quantisation stores weights as int8 and quantises activations on the fly per batch;
on CPUs with VNNI/AVX-512 the int8 GEMMs are faster than FP32 (Jacob et al., 2018).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from sift.serving.backends import CrossEncoderBackend

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import PreTrainedModel, PreTrainedTokenizerBase

OPSET = 17
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


def export(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, path: Path) -> None:
    """Export a sequence-classification model with dynamic batch and sequence axes."""
    model = model.eval().to("cpu")
    sample = tokenizer(["a query"], ["a document"], return_tensors="pt")
    args = tuple(sample[name] for name in INPUTS)
    axes = {name: {0: "batch", 1: "sequence"} for name in INPUTS} | {"logits": {0: "batch"}}
    # The TorchScript exporter is deprecated but still shipped; the torch.export-based one needs
    # the extra ``onnxscript`` dependency for no benefit on a static BERT graph.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # also TracerWarnings from shape checks while tracing
        torch.onnx.export(
            model, args, str(path), input_names=list(INPUTS), output_names=["logits"],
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
        self._tok = tokenizer
        self._device = "cpu"
        self._max_length = max_length
        self.name = name

    def _logits(self, enc: Any) -> torch.Tensor:  # noqa: ANN401 - tokenizer BatchEncoding
        feed = {name: np.asarray(enc[name], dtype=np.int64) for name in INPUTS}
        (logits,) = self._session.run(["logits"], feed)
        return torch.from_numpy(np.asarray(logits)[:, 0])
