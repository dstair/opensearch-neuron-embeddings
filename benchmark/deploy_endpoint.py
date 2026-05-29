#!/usr/bin/env python3
"""Deploy a benchmark endpoint for a compiled model variant.

Usage:
    AWS_PROFILE=<your-profile> STACK_NAME=embedding-bench-trn python benchmark/deploy_endpoint.py --model 0.6B --batch-size 1
    AWS_PROFILE=<your-profile> STACK_NAME=embedding-bench-trn python benchmark/deploy_endpoint.py --model 8B --batch-size 4
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from _common import REGION, banner, boto_session, stack_outputs

INFERENCE_DLC = (
    "763104351884.dkr.ecr.us-east-1.amazonaws.com/"
    "huggingface-pytorch-inference-neuronx:"
    "2.8.0-transformers4.55.4-neuronx-py310-sdk2.26.0-ubuntu22.04-v1.0"
)


def endpoint_name(label: str, bs: int) -> str:
    return f"qwen-{label}-bs{bs}-bench"


def discover_artifact(bucket: str, label: str, bs: int) -> str:
    s3 = boto_session().client("s3")
    prefix = f"benchmark-models/{label}-bs{bs}/"
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    candidates = []
    for page in pages:
        for obj in page.get("Contents") or []:
            if obj["Key"].endswith("model.tar.gz"):
                candidates.append((obj["LastModified"], obj["Key"]))
    if not candidates:
        sys.exit(f"No model.tar.gz under s3://{bucket}/{prefix}")
    candidates.sort(reverse=True)
    return f"s3://{bucket}/{candidates[0][1]}"


def deploy(label: str, bs: int, tp: int):
    outputs = stack_outputs()
    bucket = outputs["ArtifactBucketName"]
    role_arn = outputs["SageMakerExecutionRoleArn"]
    ep_name = endpoint_name(label, bs)
    artifact = discover_artifact(bucket, label, bs)

    sm = boto_session().client("sagemaker")
    suffix = int(time.time())
    model_name = f"{ep_name}-{suffix}"
    config_name = f"{ep_name}-cfg-{suffix}"

    banner(f"Deploying {ep_name}")
    print(f"  artifact: {artifact}")
    print(f"  tp={tp}, compiled bs={bs}")

    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": INFERENCE_DLC,
            "ModelDataUrl": artifact,
            "Environment": {
                "HF_TASK": "feature-extraction",
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                "SAGEMAKER_MODEL_SERVER_WORKERS": "1",
            },
        },
        ExecutionRoleArn=role_arn,
    )

    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "InitialInstanceCount": 1,
            "InstanceType": "ml.trn1.2xlarge",
            "InitialVariantWeight": 1.0,
            "ContainerStartupHealthCheckTimeoutInSeconds": 1800,
            "ModelDataDownloadTimeoutInSeconds": 1800,
        }],
    )

    try:
        sm.describe_endpoint(EndpointName=ep_name)
        sm.update_endpoint(EndpointName=ep_name, EndpointConfigName=config_name)
    except sm.exceptions.ClientError:
        sm.create_endpoint(EndpointName=ep_name, EndpointConfigName=config_name)

    print("Waiting for InService...", flush=True)
    while True:
        desc = sm.describe_endpoint(EndpointName=ep_name)
        status = desc["EndpointStatus"]
        print(f"  {status}", flush=True)
        if status == "InService":
            break
        if status in ("Failed", "OutOfService"):
            sys.exit(f"Endpoint failed: {desc.get('FailureReason')}")
        time.sleep(30)

    # Smoke test
    rt = boto_session().client("sagemaker-runtime")
    payload = {"inputs": ["benchmark smoke test"]}
    resp = rt.invoke_endpoint(EndpointName=ep_name, ContentType="application/json",
                              Body=json.dumps(payload))
    vectors = json.loads(resp["Body"].read())
    print(f"  ✓ dim={len(vectors[0])}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["0.6B", "4B"])
    parser.add_argument("--batch-size", required=True, type=int, choices=[1, 4])
    args = parser.parse_args()

    label = "0p6b" if args.model == "0.6B" else "4b"
    tp = 1 if args.model == "0.6B" else 2
    deploy(label, args.batch_size, tp)


if __name__ == "__main__":
    main()
