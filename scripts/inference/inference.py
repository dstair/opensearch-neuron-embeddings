"""SageMaker custom inference handler for the Qwen3 embedding model on Neuron.

Contract:
    Request body:  {"inputs": ["string", ...]}  or  {"inputs": "string"}
    Response body: [[float, ...], ...]   # list of L2-normalized vectors

This shape matches OpenSearch's `connector.pre_process.default.embedding` and
`connector.post_process.default.embedding` blueprints, so the OpenSearch
remote-model connector can call this endpoint with no custom transforms.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoTokenizer

from optimum.neuron import NeuronModelForEmbedding


MAX_SEQ_LENGTH = int(os.environ.get("MAX_SEQ_LENGTH", "512"))


def _last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def model_fn(model_dir: str) -> Dict[str, Any]:
    """Load model + tokenizer once at container start. The dict returned here
    is what the HF inference toolkit passes as `model` to predict_fn."""
    model = NeuronModelForEmbedding.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="right")
    return {"model": model, "tokenizer": tokenizer}


def input_fn(request_body: Any, content_type: str = "application/json") -> List[str]:
    """Parse the incoming request into a list of strings."""
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")
    if isinstance(request_body, str):
        payload = json.loads(request_body)
    else:
        payload = request_body

    inputs = payload.get("inputs") if isinstance(payload, dict) else payload
    if inputs is None and isinstance(payload, dict):
        inputs = payload.get("text") or payload.get("text_docs")
    if isinstance(inputs, str):
        inputs = [inputs]
    if not isinstance(inputs, list):
        raise ValueError(
            "Expected payload of shape {'inputs': ['string', ...]} "
            f"but got: {type(inputs).__name__}"
        )
    return [str(x) for x in inputs]


def predict_fn(data: List[str], model: Dict[str, Any]) -> List[List[float]]:
    """Standard HF SageMaker handler signature: (data, model).

    data:  output of input_fn (a list of strings).
    model: dict returned by model_fn (model + tokenizer).
    """
    nm = model["model"]
    tokenizer = model["tokenizer"]

    # The Neuron model was compiled for a fixed batch size of 1.
    # Iterate one input at a time; OpenSearch's `text_embedding` ingest
    # processor sends one document per request anyway.
    vectors: List[List[float]] = []
    for text in data:
        enc = tokenizer(
            [text],
            padding="max_length",
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt",
        )
        with torch.inference_mode():
            outputs = nm(**enc)
        # `optimum.neuron.NeuronModelForEmbedding` returns the pooled
        # embedding directly: a [batch, hidden_dim] tensor. Older
        # sequence-output paths returned `last_hidden_state` and required
        # last-token pooling; we keep that as a fallback for compatibility.
        if isinstance(outputs, torch.Tensor):
            tensor = outputs
        elif hasattr(outputs, "last_hidden_state"):
            tensor = outputs.last_hidden_state
        elif isinstance(outputs, (tuple, list)):
            tensor = outputs[0]
        else:
            tensor = outputs
        # Reduce to [batch, hidden_dim].
        if tensor.dim() == 3:
            if tensor.shape[1] == 1:
                # Model already pooled along the sequence dim; drop it.
                tensor = tensor.squeeze(1)
            else:
                tensor = _last_token_pool(tensor, enc["attention_mask"])
        normalized = F.normalize(tensor, p=2, dim=1)
        vectors.append(normalized.float().cpu().tolist()[0])
    return vectors


def output_fn(prediction: List[List[float]], accept: str = "application/json"):
    # The HF SageMaker inference toolkit serializes `prediction` itself, so
    # return the Python object (not a JSON string) and let the toolkit
    # encode it according to `accept`.
    return prediction
