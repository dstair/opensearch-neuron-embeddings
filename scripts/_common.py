"""Shared helpers used by 01–04 scripts."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from typing import Dict

import boto3


REGION = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
STACK_NAME = os.environ.get("STACK_NAME", "neural-search-trn")
ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "qwen-embedding-trn1")
MODEL_ID = os.environ.get("EMBEDDING_MODEL_ID", "Qwen/Qwen3-Embedding-0.6B")
EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", "1024"))


@lru_cache(maxsize=1)
def boto_session() -> boto3.session.Session:
    profile = os.environ.get("AWS_PROFILE")
    if profile:
        return boto3.session.Session(profile_name=profile, region_name=REGION)
    return boto3.session.Session(region_name=REGION)


@lru_cache(maxsize=1)
def stack_outputs() -> Dict[str, str]:
    cf = boto_session().client("cloudformation")
    resp = cf.describe_stacks(StackName=STACK_NAME)
    if not resp["Stacks"]:
        sys.exit(f"Stack {STACK_NAME} not found in {REGION}")
    outputs = resp["Stacks"][0].get("Outputs") or []
    return {o["OutputKey"]: o["OutputValue"] for o in outputs}


def require_env(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        sys.exit(f"Missing required env var: {name}")
    return val


def banner(msg: str) -> None:
    print()
    print("=" * len(msg))
    print(msg)
    print("=" * len(msg), flush=True)
