#!/usr/bin/env bash
# Run a script (or arbitrary shell command) on the bastion EC2 instance via
# SSM RunCommand. Uploads the local scripts/ tree to S3, fetches it on the
# bastion, sets up a venv, then runs the requested command and prints stdout.
#
# Required env vars:
#   AWS_PROFILE           profile with admin (or read+SSM SendCommand)
#   STACK_NAME            CFN stack name (default: neural-search-trn)
#   AWS_REGION            default: us-east-1
#   OPENSEARCH_PASS       OpenSearch admin password (forwarded as env on bastion)
#
# Optional env vars (forwarded if set):
#   OS_MODEL_ID, OPENSEARCH_USER, INDEX_NAME, BULK_CHUNK, DOC_LIMIT,
#   ENDPOINT_NAME, EMBEDDING_DIM, MODEL_ARTIFACT
#
# Usage:
#   ./scripts/run_on_bastion.sh 03_wire_opensearch.py
#   ./scripts/run_on_bastion.sh 04_ingest_and_query.py
#   ./scripts/run_on_bastion.sh -- 'curl -k https://${OPENSEARCH_HOST}/'

set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
STACK_NAME="${STACK_NAME:-neural-search-trn}"
PROFILE_FLAG=()
if [[ -n "${AWS_PROFILE:-}" ]]; then
  PROFILE_FLAG=(--profile "$AWS_PROFILE")
fi

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <script-name>.py     # runs scripts/<script>.py on bastion"
  echo "       $0 -- '<shell command>' # runs the shell command on bastion"
  exit 1
fi

# Discover bastion + OpenSearch host
BASTION_ID=$(aws cloudformation describe-stacks "${PROFILE_FLAG[@]}" --region "$REGION" \
  --stack-name "$STACK_NAME" \
  --query 'Stacks[0].Outputs[?OutputKey==`BastionInstanceId`].OutputValue' --output text)
OS_HOST=$(aws cloudformation describe-stacks "${PROFILE_FLAG[@]}" --region "$REGION" \
  --stack-name "$STACK_NAME" \
  --query 'Stacks[0].Outputs[?OutputKey==`OpenSearchDomainEndpoint`].OutputValue' --output text)
BUCKET=$(aws cloudformation describe-stacks "${PROFILE_FLAG[@]}" --region "$REGION" \
  --stack-name "$STACK_NAME" \
  --query 'Stacks[0].Outputs[?OutputKey==`ArtifactBucketName`].OutputValue' --output text)
ENDPOINT_NAME_V=$(aws cloudformation describe-stacks "${PROFILE_FLAG[@]}" --region "$REGION" \
  --stack-name "$STACK_NAME" \
  --query 'Stacks[0].Outputs[?OutputKey==`EndpointName`].OutputValue' --output text)
ENDPOINT_NAME="${ENDPOINT_NAME:-$ENDPOINT_NAME_V}"

# Ship the scripts/ tree to S3
SCRIPT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARBALL="$(mktemp -t scripts.XXXX.tar.gz)"
tar -czf "$TARBALL" -C "$SCRIPT_ROOT" scripts/
aws s3 cp "$TARBALL" "s3://${BUCKET}/scripts.tar.gz" "${PROFILE_FLAG[@]}" --quiet
rm -f "$TARBALL"

# Build env-export prefix (only forward vars that are actually set)
forward_env() {
  local out=""
  for v in OPENSEARCH_PASS OPENSEARCH_USER OS_MODEL_ID INDEX_NAME BULK_CHUNK \
           DOC_LIMIT EMBEDDING_DIM MODEL_ARTIFACT; do
    if [[ -n "${!v:-}" ]]; then
      out+=" ${v}=$(printf '%q' "${!v}")"
    fi
  done
  printf '%s' "$out"
}
ENV_EXPORTS="OPENSEARCH_HOST=$OS_HOST AWS_REGION=$REGION STACK_NAME=$STACK_NAME ENDPOINT_NAME=$ENDPOINT_NAME$(forward_env)"

# Build the command to run remotely
if [[ "$1" == "--" ]]; then
  shift
  REMOTE_CMD="$*"
else
  REMOTE_CMD=".v/bin/python $1"
fi

PRE='set -e; cd /tmp && rm -rf scripts.tar.gz scripts && '
PRE+="aws s3 cp s3://${BUCKET}/scripts.tar.gz . && tar xzf scripts.tar.gz && cd scripts && "
PRE+="python3.11 -m venv .v 2>&1 | tail -2 && .v/bin/pip install -q -r requirements.txt && "

FULL_CMD="${PRE}${ENV_EXPORTS} ${REMOTE_CMD} 2>&1"

# Submit to SSM
TMP_PARAMS=$(mktemp)
python3 - <<PY > "$TMP_PARAMS"
import json, sys
print(json.dumps({"commands": [${FULL_CMD@Q}]}))
PY

CMD_ID=$(aws ssm send-command "${PROFILE_FLAG[@]}" --region "$REGION" \
  --instance-ids "$BASTION_ID" \
  --document-name AWS-RunShellScript \
  --parameters "file://$TMP_PARAMS" \
  --comment "run_on_bastion: $1" \
  --query 'Command.CommandId' --output text)
echo "CommandId: $CMD_ID"
rm -f "$TMP_PARAMS"

sleep 5
while :; do
  STATUS=$(aws ssm get-command-invocation "${PROFILE_FLAG[@]}" --region "$REGION" \
    --command-id "$CMD_ID" --instance-id "$BASTION_ID" --query 'Status' --output text 2>/dev/null || echo Pending)
  case "$STATUS" in
    Success|Failed|Cancelled|TimedOut) break;;
  esac
  sleep 10
done

aws ssm get-command-invocation "${PROFILE_FLAG[@]}" --region "$REGION" \
  --command-id "$CMD_ID" --instance-id "$BASTION_ID" \
  --query 'StandardOutputContent' --output text
echo "===status: $STATUS==="
[[ "$STATUS" == "Success" ]]
