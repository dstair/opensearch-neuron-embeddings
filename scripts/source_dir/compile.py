"""SageMaker training-job entrypoint that compiles a Qwen3 embedding model
for AWS Neuron and stages the artifacts (compiled model + tokenizer +
inference handler) under /opt/ml/model so SageMaker tarballs them into
model.tar.gz.

Driven by environment variables that the training Estimator passes in via
hyperparameters or env:
    EMBEDDING_MODEL_ID   default: Qwen/Qwen3-Embedding-0.6B
    SEQUENCE_LENGTH      default: 512
    BATCH_SIZE           default: 1
    TENSOR_PARALLEL_SIZE default: 1
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def main() -> None:
    model_id = os.environ.get("EMBEDDING_MODEL_ID", "Qwen/Qwen3-Embedding-0.6B")
    seq_len = int(os.environ.get("SEQUENCE_LENGTH", "512"))
    batch_size = int(os.environ.get("BATCH_SIZE", "1"))
    tp = int(os.environ.get("TENSOR_PARALLEL_SIZE", "1"))

    model_dir = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    model_dir.mkdir(parents=True, exist_ok=True)

    # Lazy imports so the script can be imported without optimum-neuron present.
    from optimum.neuron import NeuronModelForEmbedding
    from transformers import AutoTokenizer

    print(f"Compiling {model_id} (seq_len={seq_len}, batch={batch_size}, tp={tp})", flush=True)

    neuron_config = NeuronModelForEmbedding.get_neuron_config(
        model_id,
        batch_size=batch_size,
        sequence_length=seq_len,
        tensor_parallel_size=tp,
        instance_type=os.environ.get("NEURON_INSTANCE_TYPE", "trn1"),
    )
    neuron_model = NeuronModelForEmbedding.export(
        model_id=model_id,
        neuron_config=neuron_config,
        load_weights=True,
    )
    neuron_model.save_pretrained(str(model_dir))
    print("Compiled model saved.", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, padding_side="right")
    tok.save_pretrained(str(model_dir))
    print("Tokenizer saved.", flush=True)

    # Stage the inference handler under code/ so HF Inference DLC picks it up.
    code_dst = model_dir / "code"
    code_dst.mkdir(parents=True, exist_ok=True)
    handler_src = Path(__file__).parent / "inference.py"
    if not handler_src.exists():
        sys.exit(f"inference.py not found next to compile.py: {handler_src}")
    shutil.copy2(handler_src, code_dst / "inference.py")

    runtime_reqs = code_dst / "requirements.txt"
    # Inference container only needs the optimum-neuron runtime classes,
    # not the [neuronx] extra (the Neuron compiler is not available on PyPI).
    runtime_reqs.write_text(
        "optimum-neuron>=0.4.5\n"
    )

    print(f"Staged: {sorted(p.name for p in model_dir.iterdir())}", flush=True)


if __name__ == "__main__":
    main()
