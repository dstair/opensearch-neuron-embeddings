#!/usr/bin/env bash
# Orchestrate the full benchmark run.
# Usage: AWS_PROFILE=<your-profile> STACK_NAME=embedding-bench-trn bash benchmark/run_all.sh
set -euo pipefail

export AWS_PROFILE="${AWS_PROFILE:-<your-profile>}"
export STACK_NAME="${STACK_NAME:-embedding-bench-trn}"
export AWS_REGION="${AWS_REGION:-us-east-1}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=== Step 1: Deploy stack ==="
aws cloudformation deploy \
  --template-file cloudformation/stack.yml \
  --stack-name "$STACK_NAME" \
  --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides \
    OperatorCidr=0.0.0.0/0 \
    OpenSearchAdminPassword=BenchTemp123! \
    VpcCidr=10.43.0.0/16 \
  --region "$AWS_REGION" \
  --profile "$AWS_PROFILE" || true
echo "Waiting for stack..."
aws cloudformation wait stack-create-complete --stack-name "$STACK_NAME" \
  --region "$AWS_REGION" --profile "$AWS_PROFILE" 2>/dev/null || true

echo "=== Step 2: Compile all models (parallel) ==="
python benchmark/compile_models.py --all
echo "Waiting for compile jobs to finish..."
echo "Monitor: aws sagemaker list-training-jobs --name-contains bench- --profile $AWS_PROFILE --region $AWS_REGION"
# Wait for all jobs
while true; do
  IN_PROGRESS=$(aws sagemaker list-training-jobs --name-contains bench- \
    --status-equals InProgress --profile "$AWS_PROFILE" --region "$AWS_REGION" \
    --query 'length(TrainingJobSummaries)' --output text 2>/dev/null || echo "0")
  [ "$IN_PROGRESS" = "0" ] && break
  echo "  $IN_PROGRESS jobs still running..."
  sleep 60
done
echo "All compile jobs complete."

echo "=== Step 3: Round 1 — 0.6B endpoints ==="
python benchmark/deploy_endpoint.py --model 0.6B --batch-size 1
python benchmark/deploy_endpoint.py --model 0.6B --batch-size 4

echo "=== Benchmark 0.6B-bs1 ==="
python benchmark/run_benchmark.py --endpoint qwen-0p6b-bs1-bench --batch-size 1

echo "=== Benchmark 0.6B-bs4 ==="
python benchmark/run_benchmark.py --endpoint qwen-0p6b-bs4-bench --batch-size 4

echo "=== Cleanup Round 1 endpoints ==="
aws sagemaker delete-endpoint --endpoint-name qwen-0p6b-bs1-bench \
  --profile "$AWS_PROFILE" --region "$AWS_REGION" || true
aws sagemaker delete-endpoint --endpoint-name qwen-0p6b-bs4-bench \
  --profile "$AWS_PROFILE" --region "$AWS_REGION" || true

echo "=== Step 4: Round 2 — 8B endpoints ==="
python benchmark/deploy_endpoint.py --model 8B --batch-size 1
python benchmark/deploy_endpoint.py --model 8B --batch-size 4

echo "=== Benchmark 8B-bs1 ==="
python benchmark/run_benchmark.py --endpoint qwen-8b-bs1-bench --batch-size 1

echo "=== Benchmark 8B-bs4 ==="
python benchmark/run_benchmark.py --endpoint qwen-8b-bs4-bench --batch-size 4

echo "=== Cleanup Round 2 endpoints ==="
aws sagemaker delete-endpoint --endpoint-name qwen-8b-bs1-bench \
  --profile "$AWS_PROFILE" --region "$AWS_REGION" || true
aws sagemaker delete-endpoint --endpoint-name qwen-8b-bs4-bench \
  --profile "$AWS_PROFILE" --region "$AWS_REGION" || true

echo "=== Done! Results in benchmark/results/ ==="
ls -la benchmark/results/
