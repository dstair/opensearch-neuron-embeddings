#!/usr/bin/env python3
"""Wire OpenSearch to the SageMaker embedding endpoint via the ML connector.

Creates (idempotently):
  1. Backend-role mapping for ml_full_access -> our IAM role.
  2. Cluster settings to allow remote-model registration.
  3. ML connector pointing at the SageMaker endpoint.
  4. Registered remote model + deploy.
  5. Ingest pipeline `qwen-embedding-pipeline`.
  6. k-NN index `movies` with the ingest pipeline as the default.

Required env vars:
    AWS_PROFILE              (e.g. <your-profile>)
    STACK_NAME               CloudFormation stack name
    AWS_REGION               default: us-east-1
    OPENSEARCH_HOST          hostname or host:port the script reaches OpenSearch on.
                             If you are using the SSM port-forward from the stack output,
                             this is `localhost:9443`.
    OPENSEARCH_USER          default: admin
    OPENSEARCH_PASS          (required) OpenSearch admin password

Optional:
    INDEX_NAME               default: movies
    PIPELINE_NAME            default: qwen-embedding-pipeline
    EMBEDDING_DIM            default: 1024
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    EMBEDDING_DIM,
    ENDPOINT_NAME,
    REGION,
    banner,
    require_env,
    stack_outputs,
)

import boto3  # noqa: E402
import requests  # noqa: E402
from requests.auth import HTTPBasicAuth  # noqa: E402

requests.packages.urllib3.disable_warnings()  # type: ignore[attr-defined]


def _sigv4_auth():
    """Return a requests-aws4auth Auth object for SigV4 signing, or None."""
    try:
        from requests_aws4auth import AWS4Auth
    except ImportError:
        return None
    creds = boto3.session.Session().get_credentials()
    if creds is None:
        return None
    creds = creds.get_frozen_credentials()
    return AWS4Auth(
        creds.access_key, creds.secret_key, REGION, "es",
        session_token=creds.token,
    )


INDEX_NAME = os.environ.get("INDEX_NAME", "movies")
PIPELINE_NAME = os.environ.get("PIPELINE_NAME", "qwen-embedding-pipeline")
TEXT_FIELD = "title_plus_plot"
EMBED_FIELD = "embedding"


class OSError(RuntimeError):
    pass


class OS:
    def __init__(self, host: str, user: str, password: str, *, use_sigv4: bool = False) -> None:
        if "://" not in host:
            host = f"https://{host}"
        self.base = host.rstrip("/")
        self.use_sigv4 = use_sigv4
        if use_sigv4:
            self.auth = _sigv4_auth()
            if self.auth is None:
                raise RuntimeError(
                    "SigV4 auth requested but boto3 credentials or "
                    "requests-aws4auth are unavailable."
                )
        else:
            self.auth = HTTPBasicAuth(user, password)

    def request(self, method: str, path: str, body: Optional[Dict[str, Any]] = None,
                ok_codes=(200, 201)) -> Dict[str, Any]:
        url = f"{self.base}{path}"
        r = requests.request(
            method, url, json=body, auth=self.auth, verify=False, timeout=120,
            headers={"Content-Type": "application/json"},
        )
        if r.status_code not in ok_codes:
            raise OSError(f"{method} {path} -> {r.status_code}\n{r.text}")
        if not r.text:
            return {}
        try:
            return r.json()
        except json.JSONDecodeError:
            return {"_raw": r.text}

    def get(self, path: str, **kw):
        return self.request("GET", path, **kw)

    def put(self, path: str, body, **kw):
        return self.request("PUT", path, body, **kw)

    def post(self, path: str, body, **kw):
        return self.request("POST", path, body, **kw)


def configure_security(os_client: OS, sm_invoke_role_arn: str,
                       caller_iam_role_arn: Optional[str]) -> None:
    """Map roles via the FGAC API.

    - `ml_full_access` is mapped to the OpenSearch->SageMaker connector role
      (this is what the connector framework checks at runtime).
    - `all_access` is mapped to `caller_iam_role_arn` (the IAM role this
      script will sign requests with after the initial bootstrap), so the
      script can run subsequent operations via SigV4 with `iam:PassRole`
      privileges on the connector role.
    """
    banner("Map ml_full_access -> SageMaker invoker role")
    os_client.put(
        "/_plugins/_security/api/rolesmapping/ml_full_access",
        {
            "backend_roles": [sm_invoke_role_arn],
            "hosts": [],
            "users": ["admin"],
        },
    )
    print("  ok")

    if caller_iam_role_arn:
        banner("Map all_access -> caller IAM role")
        os_client.put(
            "/_plugins/_security/api/rolesmapping/all_access",
            {
                "backend_roles": [caller_iam_role_arn],
                "hosts": [],
                "users": ["admin"],
            },
        )
        print("  ok")


def configure_cluster_settings(os_client: OS) -> None:
    """Configure ML Commons cluster settings.

    Note: Amazon OpenSearch Service restricts which `_cluster/settings` keys
    callers can write. Most ml_commons.* settings are *not* in the allowlist,
    but Amazon OpenSearch Service ships sensible defaults (e.g. SageMaker
    runtime is in the trusted-connector regex by default). We try to set
    only the well-known overrideable knob for non-ML nodes; if even that is
    rejected, we proceed.
    """
    banner("Enable remote ML connectors")
    body = {
        "persistent": {
            "plugins.ml_commons.only_run_on_ml_node": False,
        }
    }
    try:
        os_client.put("/_cluster/settings", body)
        print("  ok")
    except OSError as e:
        # Amazon OpenSearch Service ships sensible defaults; if even the
        # non-ML-node knob is rejected, continue.
        print(f"  skipped (managed-service default applies): {e}")


def create_connector(os_client: OS, role_arn: str, endpoint_name: str) -> str:
    banner("Create / replace ML connector")
    existing = os_client.post("/_plugins/_ml/connectors/_search",
                              {"query": {"term": {"name.keyword": "qwen-embedding-trn1"}}},
                              ok_codes=(200,))
    for hit in (existing.get("hits", {}).get("hits") or []):
        cid = hit.get("_id")
        if cid:
            print(f"  deleting existing connector {cid}")
            os_client.request("DELETE", f"/_plugins/_ml/connectors/{cid}", ok_codes=(200, 404))

    sagemaker_url = (
        f"https://runtime.sagemaker.{REGION}.amazonaws.com/endpoints/{endpoint_name}/invocations"
    )
    body = {
        "name": "qwen-embedding-trn1",
        "description": "Qwen3 Embedding 0.6B served on AWS Trainium via SageMaker",
        "version": 1,
        "protocol": "aws_sigv4",
        "credential": {"roleArn": role_arn},
        "parameters": {"region": REGION, "service_name": "sagemaker"},
        "actions": [
            {
                "action_type": "predict",
                "method": "POST",
                "url": sagemaker_url,
                "headers": {"content-type": "application/json"},
                "request_body": "{ \"inputs\": ${parameters.input} }",
                "pre_process_function": "connector.pre_process.default.embedding",
                "post_process_function": "connector.post_process.default.embedding",
            }
        ],
    }
    resp = os_client.post("/_plugins/_ml/connectors/_create", body)
    cid = resp["connector_id"]
    print(f"  connector_id: {cid}")
    return cid


def register_and_deploy_model(os_client: OS, connector_id: str) -> str:
    banner("Register + deploy remote model")
    register_body = {
        "name": "qwen-embedding-trn1",
        "function_name": "remote",
        "description": "Qwen3 Embedding 0.6B (remote SageMaker)",
        "connector_id": connector_id,
    }
    resp = os_client.post("/_plugins/_ml/models/_register", register_body)
    task_id = resp["task_id"]
    print(f"  register task_id: {task_id}")

    model_id = None
    for _ in range(60):
        task = os_client.get(f"/_plugins/_ml/tasks/{task_id}")
        state = task.get("state")
        print(f"  task state: {state}")
        if state == "COMPLETED":
            model_id = task["model_id"]
            break
        if state in ("FAILED", "STOPPED"):
            sys.exit(f"Register task failed: {task}")
        time.sleep(2)
    if not model_id:
        sys.exit("Timed out waiting for model registration")

    print(f"  model_id: {model_id}")
    deploy = os_client.post(f"/_plugins/_ml/models/{model_id}/_deploy", {})
    deploy_task_id = deploy["task_id"]
    print(f"  deploy task_id: {deploy_task_id}")
    for _ in range(60):
        task = os_client.get(f"/_plugins/_ml/tasks/{deploy_task_id}")
        state = task.get("state")
        print(f"  deploy state: {state}")
        if state == "COMPLETED":
            return model_id
        if state in ("FAILED", "STOPPED"):
            sys.exit(f"Deploy task failed: {task}")
        time.sleep(2)
    sys.exit("Timed out waiting for model deploy")


def create_pipeline(os_client: OS, model_id: str) -> None:
    banner(f"Create ingest pipeline {PIPELINE_NAME}")
    body = {
        "description": "Generate embeddings via the SageMaker-hosted Qwen3 model",
        "processors": [
            {
                "text_embedding": {
                    "model_id": model_id,
                    "field_map": {TEXT_FIELD: EMBED_FIELD},
                }
            }
        ],
    }
    os_client.put(f"/_ingest/pipeline/{PIPELINE_NAME}", body)
    print("  ok")


def create_index(os_client: OS) -> None:
    banner(f"Create index {INDEX_NAME}")
    os_client.request("DELETE", f"/{INDEX_NAME}", ok_codes=(200, 404))
    body = {
        "settings": {
            "index": {
                "knn": True,
                "default_pipeline": PIPELINE_NAME,
                "number_of_shards": 1,
                "number_of_replicas": 0,
            }
        },
        "mappings": {
            "properties": {
                "title": {"type": "text"},
                "plot": {"type": "text"},
                TEXT_FIELD: {"type": "text"},
                EMBED_FIELD: {
                    "type": "knn_vector",
                    "dimension": EMBEDDING_DIM,
                    "method": {
                        "engine": "faiss",
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                    },
                },
            }
        },
    }
    os_client.put(f"/{INDEX_NAME}", body)
    print("  ok")


def _detect_caller_iam_role_arn() -> Optional[str]:
    """If running under an EC2 instance role / SageMaker / Lambda, return the
    IAM role ARN of the caller; otherwise return None.
    """
    sts = boto3.session.Session().client("sts")
    try:
        ident = sts.get_caller_identity()
    except Exception:
        return None
    arn = ident.get("Arn", "")
    # Assumed-role ARNs look like arn:aws:sts::ACC:assumed-role/ROLE/SESSION.
    # Convert to the underlying role ARN: arn:aws:iam::ACC:role/ROLE.
    if ":assumed-role/" in arn:
        parts = arn.split(":assumed-role/")
        acc = parts[0].split(":")[-1]
        role = parts[1].split("/")[0]
        return f"arn:aws:iam::{acc}:role/{role}"
    return None


def main() -> None:
    outputs = stack_outputs()
    sm_invoke_role_arn = outputs["OpenSearchInvokeSageMakerRoleArn"]
    endpoint_name = outputs.get("EndpointName", ENDPOINT_NAME)

    host = require_env("OPENSEARCH_HOST")
    user = os.environ.get("OPENSEARCH_USER", "admin")
    password = require_env("OPENSEARCH_PASS")
    caller_iam_role_arn = _detect_caller_iam_role_arn()

    # Step 1: bootstrap role mappings via FGAC basic auth.
    bootstrap = OS(host, user, password)
    banner(f"Wiring OpenSearch at {host}")
    bootstrap.get("/")  # connectivity check
    configure_security(bootstrap, sm_invoke_role_arn, caller_iam_role_arn)
    configure_cluster_settings(bootstrap)

    # Step 2: subsequent operations need IAM `iam:PassRole`. If we have an
    # IAM role mapped to all_access, switch to SigV4 auth using it. Otherwise
    # fall back to basic-auth (which works only if the master user account
    # itself has `iam:PassRole`).
    if caller_iam_role_arn and _sigv4_auth() is not None:
        os_client = OS(host, user, password, use_sigv4=True)
        print(f"  using SigV4 auth as {caller_iam_role_arn}")
    else:
        os_client = bootstrap
        print("  using FGAC basic auth (caller has no IAM role)")

    connector_id = create_connector(os_client, sm_invoke_role_arn, endpoint_name)
    model_id = register_and_deploy_model(os_client, connector_id)
    create_pipeline(os_client, model_id)
    create_index(os_client)

    banner("Done")
    print(f"  connector_id: {connector_id}")
    print(f"  model_id:     {model_id}")
    print(f"  index:        {INDEX_NAME}")
    print(f"  pipeline:     {PIPELINE_NAME}")
    print()
    print(f"Persist the model id for the query script:")
    print(f"  export OS_MODEL_ID={model_id}")


if __name__ == "__main__":
    main()
