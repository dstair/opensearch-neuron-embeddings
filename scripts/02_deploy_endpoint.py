#!/usr/bin/env python3
"""Create the SageMaker real-time endpoint that serves the compiled Qwen3
embedding model on ml.trn1.2xlarge.

Required env vars:
    AWS_PROFILE          (e.g. <your-profile>)
    STACK_NAME           CloudFormation stack name
    AWS_REGION           default: us-east-1

Optional env vars:
    MODEL_ARTIFACT       s3:// path to model.tar.gz produced by 01_compile_model.py.
                         If unset, the script auto-discovers the latest object
                         under s3://<bucket>/models/qwen-embedding-0p6B/.
    ENDPOINT_NAME        default: qwen-embedding-trn1
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    EMBEDDING_DIM,
    ENDPOINT_NAME,
    REGION,
    banner,
    boto_session,
    stack_outputs,
)


# Hugging Face PyTorch *inference* Neuron DLC (us-east-1, latest at planning).
INFERENCE_DLC_URI = (
    "763104351884.dkr.ecr.us-east-1.amazonaws.com/"
    "huggingface-pytorch-inference-neuronx:"
    "2.8.0-transformers4.55.4-neuronx-py310-sdk2.26.0-ubuntu22.04-v1.0"
)
INSTANCE_TYPE = "ml.trn1.2xlarge"


def _discover_artifact(bucket: str) -> str:
    s3 = boto_session().client("s3")
    prefix = "models/qwen-embedding-0p6B/"
    paginator = s3.get_paginator("list_objects_v2")
    candidates = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents") or []:
            if obj["Key"].endswith("/model.tar.gz") or obj["Key"].endswith("model.tar.gz"):
                candidates.append((obj["LastModified"], obj["Key"]))
    if not candidates:
        sys.exit(
            f"No model.tar.gz under s3://{bucket}/{prefix}. "
            "Run 01_compile_model.py first or set MODEL_ARTIFACT."
        )
    candidates.sort(reverse=True)
    return f"s3://{bucket}/{candidates[0][1]}"


def _create_model(sm, model_name: str, role_arn: str, model_data: str) -> None:
    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": INFERENCE_DLC_URI,
            "Mode": "SingleModel",
            "ModelDataUrl": model_data,
            "Environment": {
                "HF_TASK": "feature-extraction",
                # SageMaker HF inference toolkit picks up code/inference.py
                # from inside model.tar.gz; these vars make it explicit:
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                # Pin to a single MMS worker per model. With tp_degree=1
                # the model claims 1 NeuronCore; trn1.2xlarge has 2 cores;
                # MMS's default of 2 workers would have each worker claim
                # cores and the second worker would fail.
                "SAGEMAKER_MODEL_SERVER_WORKERS": "1",
            },
        },
        ExecutionRoleArn=role_arn,
    )


def _create_endpoint_config(sm, config_name: str, model_name: str) -> None:
    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "InitialInstanceCount": 1,
                "InstanceType": INSTANCE_TYPE,
                "InitialVariantWeight": 1.0,
                "ContainerStartupHealthCheckTimeoutInSeconds": 1800,
                "ModelDataDownloadTimeoutInSeconds": 1800,
            }
        ],
    )


def _wait_in_service(sm, endpoint_name: str) -> None:
    print(f"Waiting for endpoint {endpoint_name} to be InService...", flush=True)
    while True:
        desc = sm.describe_endpoint(EndpointName=endpoint_name)
        status = desc["EndpointStatus"]
        print(f"  status: {status}", flush=True)
        if status == "InService":
            return
        if status in ("Failed", "OutOfService"):
            sys.exit(f"Endpoint reached terminal state: {status}: {desc.get('FailureReason')}")
        time.sleep(20)


def _smoke_test(rt, endpoint_name: str) -> None:
    payload = {"inputs": ["hello world", "ola mundo"]}
    resp = rt.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Body=json.dumps(payload),
    )
    body = resp["Body"].read().decode("utf-8")
    vectors = json.loads(body)
    if not isinstance(vectors, list) or not isinstance(vectors[0], list):
        sys.exit(f"Unexpected response shape: {body[:200]}")
    dim = len(vectors[0])
    print(f"  got {len(vectors)} vectors of dim {dim}")
    if dim != EMBEDDING_DIM:
        print(
            f"  WARNING: expected dim {EMBEDDING_DIM}, got {dim}. "
            "Update EMBEDDING_DIM env var or the OpenSearch index mapping accordingly."
        )


def main() -> None:
    outputs = stack_outputs()
    bucket = outputs["ArtifactBucketName"]
    role_arn = outputs["SageMakerExecutionRoleArn"]
    endpoint_name = outputs.get("EndpointName", ENDPOINT_NAME)

    artifact = os.environ.get("MODEL_ARTIFACT") or _discover_artifact(bucket)

    sm = boto_session().client("sagemaker")
    rt = boto_session().client("sagemaker-runtime")

    suffix = int(time.time())
    model_name = f"{endpoint_name}-{suffix}"
    config_name = f"{endpoint_name}-cfg-{suffix}"

    banner(f"Creating SageMaker model {model_name}")
    print(f"  artifact: {artifact}")
    print(f"  image:    {INFERENCE_DLC_URI}")
    print(f"  role:     {role_arn}")
    _create_model(sm, model_name, role_arn, artifact)

    banner(f"Creating endpoint config {config_name}")
    _create_endpoint_config(sm, config_name, model_name)

    try:
        sm.describe_endpoint(EndpointName=endpoint_name)
        banner(f"Updating existing endpoint {endpoint_name}")
        sm.update_endpoint(EndpointName=endpoint_name, EndpointConfigName=config_name)
    except sm.exceptions.ClientError as e:  # type: ignore[attr-defined]
        msg = str(e)
        if "Could not find endpoint" not in msg and "ValidationException" not in msg:
            raise
        banner(f"Creating endpoint {endpoint_name}")
        sm.create_endpoint(EndpointName=endpoint_name, EndpointConfigName=config_name)

    _wait_in_service(sm, endpoint_name)

    banner("Smoke test")
    _smoke_test(rt, endpoint_name)
    print()
    print(f"Endpoint {endpoint_name} is ready in {REGION}.")


if __name__ == "__main__":
    main()
