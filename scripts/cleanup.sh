#!/usr/bin/env bash
# Tear down everything created by this guide.
#
# Required env:
#   AWS_PROFILE   (e.g. <your-profile>)
#   STACK_NAME    CloudFormation stack name
#
# Optional env:
#   AWS_REGION    default: us-east-1
#   ENDPOINT_NAME default: qwen-embedding-trn1

set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
STACK_NAME="${STACK_NAME:?Set STACK_NAME}"
ENDPOINT_NAME="${ENDPOINT_NAME:-qwen-embedding-trn1}"
PROFILE_FLAG=()
if [[ -n "${AWS_PROFILE:-}" ]]; then
  PROFILE_FLAG=(--profile "$AWS_PROFILE")
fi

echo "Region:        $REGION"
echo "Stack:         $STACK_NAME"
echo "Endpoint:      $ENDPOINT_NAME"
echo
read -r -p "Delete the SageMaker endpoint, S3 bucket contents, and CloudFormation stack? [type 'yes' to proceed] " confirm
if [[ "$confirm" != "yes" ]]; then
  echo "Aborted."
  exit 1
fi

# 1) Look up the bucket from stack outputs (best-effort; stack may already be gone).
BUCKET=""
if BUCKET=$(aws cloudformation describe-stacks "${PROFILE_FLAG[@]}" --region "$REGION" \
    --stack-name "$STACK_NAME" \
    --query 'Stacks[0].Outputs[?OutputKey==`ArtifactBucketName`].OutputValue' \
    --output text 2>/dev/null) && [[ -n "$BUCKET" && "$BUCKET" != "None" ]]; then
  echo "Bucket:        $BUCKET"
fi

# 2) Delete the SageMaker endpoint, config, and model (ignore errors if absent).
echo
echo "[1/4] Deleting SageMaker endpoint $ENDPOINT_NAME ..."
ENDPOINT_CONFIG=""
if ENDPOINT_CONFIG=$(aws sagemaker describe-endpoint "${PROFILE_FLAG[@]}" --region "$REGION" \
    --endpoint-name "$ENDPOINT_NAME" \
    --query 'EndpointConfigName' --output text 2>/dev/null); then
  aws sagemaker delete-endpoint "${PROFILE_FLAG[@]}" --region "$REGION" \
    --endpoint-name "$ENDPOINT_NAME" || true
fi

if [[ -n "$ENDPOINT_CONFIG" && "$ENDPOINT_CONFIG" != "None" ]]; then
  echo "[2/4] Deleting endpoint config $ENDPOINT_CONFIG ..."
  MODEL_NAME=$(aws sagemaker describe-endpoint-config "${PROFILE_FLAG[@]}" --region "$REGION" \
      --endpoint-config-name "$ENDPOINT_CONFIG" \
      --query 'ProductionVariants[0].ModelName' --output text 2>/dev/null || echo "")
  aws sagemaker delete-endpoint-config "${PROFILE_FLAG[@]}" --region "$REGION" \
    --endpoint-config-name "$ENDPOINT_CONFIG" || true
  if [[ -n "$MODEL_NAME" && "$MODEL_NAME" != "None" ]]; then
    echo "       Deleting model $MODEL_NAME ..."
    aws sagemaker delete-model "${PROFILE_FLAG[@]}" --region "$REGION" \
      --model-name "$MODEL_NAME" || true
  fi
fi

# 3) Empty the S3 bucket (versions + delete markers).
if [[ -n "$BUCKET" ]]; then
  echo "[3/4] Emptying S3 bucket $BUCKET ..."
  aws s3api list-object-versions "${PROFILE_FLAG[@]}" --bucket "$BUCKET" \
    --output json --query '{Objects: Versions[].{Key:Key,VersionId:VersionId}}' \
    > /tmp/versions.json 2>/dev/null || true
  if [[ -s /tmp/versions.json ]] && grep -q '"Key"' /tmp/versions.json; then
    aws s3api delete-objects "${PROFILE_FLAG[@]}" --bucket "$BUCKET" \
      --delete file:///tmp/versions.json >/dev/null || true
  fi
  aws s3api list-object-versions "${PROFILE_FLAG[@]}" --bucket "$BUCKET" \
    --output json --query '{Objects: DeleteMarkers[].{Key:Key,VersionId:VersionId}}' \
    > /tmp/markers.json 2>/dev/null || true
  if [[ -s /tmp/markers.json ]] && grep -q '"Key"' /tmp/markers.json; then
    aws s3api delete-objects "${PROFILE_FLAG[@]}" --bucket "$BUCKET" \
      --delete file:///tmp/markers.json >/dev/null || true
  fi
  aws s3 rm "s3://${BUCKET}" --recursive "${PROFILE_FLAG[@]}" --region "$REGION" || true
fi

# 4) Delete the CFN stack.
echo "[4/4] Deleting CloudFormation stack $STACK_NAME ..."
aws cloudformation delete-stack "${PROFILE_FLAG[@]}" --region "$REGION" --stack-name "$STACK_NAME"
aws cloudformation wait stack-delete-complete "${PROFILE_FLAG[@]}" --region "$REGION" --stack-name "$STACK_NAME"
echo "Done."
