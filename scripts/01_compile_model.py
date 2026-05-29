#!/usr/bin/env python3
"""Submit a SageMaker training job on ml.trn1.2xlarge that compiles
Qwen/Qwen3-Embedding-0.6B for AWS Neuron and uploads the resulting
model.tar.gz (compiled model + tokenizer + inference handler) to S3.

Required env vars:
    AWS_PROFILE          (e.g. <your-profile>)
    STACK_NAME           CloudFormation stack name from cloudformation/stack.yml
    AWS_REGION           default: us-east-1

Optional env vars:
    EMBEDDING_MODEL_ID   default: Qwen/Qwen3-Embedding-0.6B
    SEQUENCE_LENGTH      default: 512
    BATCH_SIZE           default: 1
    TENSOR_PARALLEL_SIZE default: 1
    JOB_NAME             default: qwen-embedding-compile-<timestamp>
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

# Allow running as `python scripts/01_compile_model.py` from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import REGION, STACK_NAME, MODEL_ID, banner, boto_session, stack_outputs  # noqa: E402

import sagemaker  # noqa: E402
from sagemaker.estimator import Estimator  # noqa: E402


# Hugging Face PyTorch *training* Neuron DLC (us-east-1, latest at planning).
TRAINING_DLC_URI = (
    "763104351884.dkr.ecr.us-east-1.amazonaws.com/"
    "huggingface-pytorch-training-neuronx:"
    "2.8-transformers4.55-neuronx-py310-sdk2.26.0-ubuntu22.04-v2"
)
INSTANCE_TYPE = "ml.trn1.2xlarge"


def _make_source_dir() -> str:
    """Stage source_dir/ + inference/inference.py into a temp dir for upload."""
    here = Path(__file__).resolve().parent
    src = here / "source_dir"
    handler = here / "inference" / "inference.py"
    if not src.exists():
        sys.exit(f"Missing {src}")
    if not handler.exists():
        sys.exit(f"Missing {handler}")

    tmp = Path(tempfile.mkdtemp(prefix="qwen-compile-src-"))
    for p in src.iterdir():
        shutil.copy2(p, tmp / p.name)
    shutil.copy2(handler, tmp / "inference.py")
    return str(tmp)


def main() -> None:
    outputs = stack_outputs()
    bucket = outputs["ArtifactBucketName"]
    role_arn = outputs["SageMakerExecutionRoleArn"]

    sess = sagemaker.Session(boto_session=boto_session())
    job_name = os.environ.get("JOB_NAME") or f"qwen-embed-compile-{int(time.time())}"

    banner(f"Submitting compile training job: {job_name}")
    print(f"  region:       {REGION}")
    print(f"  bucket:       {bucket}")
    print(f"  role:         {role_arn}")
    print(f"  instance:     {INSTANCE_TYPE}")
    print(f"  image:        {TRAINING_DLC_URI}")
    print(f"  model:        {MODEL_ID}")

    source_dir = _make_source_dir()
    output_path = f"s3://{bucket}/models/qwen-embedding-0p6B/"

    env = {
        "EMBEDDING_MODEL_ID": MODEL_ID,
        "SEQUENCE_LENGTH": os.environ.get("SEQUENCE_LENGTH", "512"),
        "BATCH_SIZE": os.environ.get("BATCH_SIZE", "1"),
        "TENSOR_PARALLEL_SIZE": os.environ.get("TENSOR_PARALLEL_SIZE", "1"),
    }

    estimator = Estimator(
        image_uri=TRAINING_DLC_URI,
        role=role_arn,
        instance_count=1,
        instance_type=INSTANCE_TYPE,
        sagemaker_session=sess,
        output_path=output_path,
        source_dir=source_dir,
        entry_point="compile.py",
        environment=env,
        max_run=4 * 60 * 60,  # 4h cap; compile usually completes in ~30m
        disable_profiler=True,
        debugger_hook_config=False,
    )

    estimator.fit(job_name=job_name, wait=True, logs="All")

    artifact = estimator.model_data
    banner("Compile training job finished")
    print(f"model.tar.gz: {artifact}")
    print()
    print(f"Set this as MODEL_ARTIFACT before running 02_deploy_endpoint.py:")
    print(f"  export MODEL_ARTIFACT={artifact}")


if __name__ == "__main__":
    main()
