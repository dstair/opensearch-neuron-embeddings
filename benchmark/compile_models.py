#!/usr/bin/env python3
"""Compile embedding model variants for benchmarking.

Usage:
    AWS_PROFILE=<your-profile> STACK_NAME=embedding-bench-trn python benchmark/compile_models.py [--model 0.6B|8B] [--batch-size 1|4] [--all]

With --all, submits all 4 compile jobs (does NOT wait — they run in parallel).
Without --all, submits one job and waits for completion.
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from _common import REGION, banner, boto_session, stack_outputs

import sagemaker
from sagemaker.estimator import Estimator

TRAINING_DLC = (
    "763104351884.dkr.ecr.us-east-1.amazonaws.com/"
    "huggingface-pytorch-training-neuronx:"
    "2.8-transformers4.55-neuronx-py310-sdk2.26.0-ubuntu22.04-v2"
)

VARIANTS = [
    {"model_id": "Qwen/Qwen3-Embedding-0.6B", "label": "0p6b", "tp": 1, "bs": 1},
    {"model_id": "Qwen/Qwen3-Embedding-0.6B", "label": "0p6b", "tp": 1, "bs": 4},
    {"model_id": "Qwen/Qwen3-Embedding-4B", "label": "4b", "tp": 2, "bs": 1},
    {"model_id": "Qwen/Qwen3-Embedding-4B", "label": "4b", "tp": 2, "bs": 4},
]


def _make_source_dir() -> str:
    """Stage source_dir + inference.py into temp dir."""
    scripts = Path(__file__).resolve().parent.parent / "scripts"
    src = scripts / "source_dir"
    handler = scripts / "inference" / "inference.py"
    tmp = Path(tempfile.mkdtemp(prefix="bench-compile-"))
    for p in src.iterdir():
        shutil.copy2(p, tmp / p.name)
    shutil.copy2(handler, tmp / "inference.py")
    return str(tmp)


def submit_compile(variant: dict, outputs: dict, sess, wait: bool = True) -> str:
    bucket = outputs["ArtifactBucketName"]
    role_arn = outputs["SageMakerExecutionRoleArn"]
    label = variant["label"]
    bs = variant["bs"]
    job_name = f"bench-{label}-bs{bs}-{int(time.time())}"
    output_path = f"s3://{bucket}/benchmark-models/{label}-bs{bs}/"

    banner(f"Compile: {variant['model_id']} tp={variant['tp']} bs={bs}")
    print(f"  job: {job_name}")

    estimator = Estimator(
        image_uri=TRAINING_DLC,
        role=role_arn,
        instance_count=1,
        instance_type="ml.trn1.2xlarge",
        sagemaker_session=sess,
        output_path=output_path,
        source_dir=_make_source_dir(),
        entry_point="compile.py",
        environment={
            "EMBEDDING_MODEL_ID": variant["model_id"],
            "SEQUENCE_LENGTH": "512",
            "BATCH_SIZE": str(bs),
            "TENSOR_PARALLEL_SIZE": str(variant["tp"]),
        },
        max_run=4 * 3600,
        disable_profiler=True,
        debugger_hook_config=False,
    )
    estimator.fit(job_name=job_name, wait=wait, logs="All" if wait else "None")
    if wait:
        print(f"  artifact: {estimator.model_data}")
        return estimator.model_data
    return job_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["0.6B", "4B"])
    parser.add_argument("--batch-size", type=int, choices=[1, 4])
    parser.add_argument("--all", action="store_true", help="Submit all 4 jobs sequentially")
    args = parser.parse_args()

    outputs = stack_outputs()
    sess = sagemaker.Session(boto_session=boto_session())

    if args.all:
        # Training quota is 1 for ml.trn1.2xlarge — run sequentially.
        for v in VARIANTS:
            submit_compile(v, outputs, sess, wait=True)
        print("\nAll compile jobs completed.")
    else:
        targets = [v for v in VARIANTS
                   if (args.model is None or v["label"] == ("0p6b" if args.model == "0.6B" else "4b"))
                   and (args.batch_size is None or v["bs"] == args.batch_size)]
        if not targets:
            sys.exit("No matching variant. Use --model 0.6B|8B and/or --batch-size 1|4")
        for v in targets:
            submit_compile(v, outputs, sess, wait=True)


if __name__ == "__main__":
    main()
