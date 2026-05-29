# Neural search on Amazon OpenSearch Service backed by an AWS Trainium embedding model

This guide walks you end-to-end from an empty AWS account to a working
semantic-search pipeline:

1. A CloudFormation stack provisions a VPC, a single-node Amazon OpenSearch
   Service domain (VPC-attached), an S3 bucket for model artifacts, IAM roles,
   and a small SSM-managed bastion EC2 instance.
2. A SageMaker training job on `ml.trn1.2xlarge` compiles
   [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
   with [Optimum Neuron](https://huggingface.co/docs/optimum-neuron) and
   uploads `model.tar.gz` to S3.
3. A SageMaker real-time endpoint (also `ml.trn1.2xlarge`) serves the
   compiled model with the Hugging Face Neuron Inference DLC plus a small
   custom handler that returns L2-normalized embeddings.
4. OpenSearch's
   [ML connector](https://aws.amazon.com/blogs/big-data/power-neural-search-with-ai-ml-connectors-in-amazon-opensearch-service/)
   wires the endpoint into a `text_embedding` ingest pipeline. A k-NN index
   stores both the document text and its vector.
5. A small AWS workshops [IMDB
   dataset](https://static.us-east-1.prod.workshops.aws/public/7e14b4fe-7cda-4101-82f4-c7ecfb50b81e/static/search/imdb-data-for-indexing.txt)
   (~1500 movies) is bulk-ingested. As OpenSearch ingests each document it
   calls SageMaker for the embedding. Sample neural queries demonstrate
   semantic matching.

```
                ┌──────────────────────────────────────────────────┐
                │                  VPC (us-east-1)                 │
                │  ┌───────────┐  public                           │
                │  │  Bastion  │ ◀────── you run wiring scripts    │
                │  │ (t3.micro)│         here, via SSM RunCommand  │
                │  └─────┬─────┘                                   │
                │        │ HTTPS (443) inside VPC                  │
                │        ▼                                         │
                │  ┌──────────────────────┐                        │
                │  │ OpenSearch (1× m7g.  │                        │
                │  │ medium.search, OS3.5)│                        │
                │  └────────┬─────────────┘                        │
                │           │ SigV4 InvokeEndpoint                 │
                └───────────┼──────────────────────────────────────┘
                            ▼
                   ┌─────────────────────┐
                   │ SageMaker endpoint  │ ml.trn1.2xlarge
                   │ HF Neuron Inference │
                   │ DLC + inference.py  │
                   └──────────┬──────────┘
                              │ pulls model.tar.gz
                              ▼
                         ┌─────────┐
                         │   S3    │
                         └─────────┘
                              ▲
                              │ writes model.tar.gz
                              │
                   ┌──────────┴──────────┐
                   │ SageMaker training  │
                   │ job (ml.trn1.2xl)   │
                   │ optimum-neuron      │
                   │ compile.py          │
                   └─────────────────────┘
```

## Why these choices

- **Region: `us-east-1`.** SageMaker `ml.trn1.2xlarge` real-time endpoint
  capacity has a non-zero default quota in `us-east-1`. `ml.trn2.*` is
  generally available for SageMaker training/cluster usage but is not yet a
  SageMaker endpoint SKU in most regions, so this guide uses Trainium1.
  **Endpoint availability varies by region** — check the SageMaker pricing
  page or Service Quotas in your target region before adapting this guide
  elsewhere.
- **Model: `Qwen/Qwen3-Embedding-0.6B`.** 1024-dim embeddings, multilingual,
  fits comfortably on a single Trainium1 chip.
- **OpenSearch: 3.5, single `m7g.medium.search` data node, no dedicated
  cluster manager.** Cheapest viable single-node domain with full
  fine-grained access control and the ML Commons / neural-search plugins.

## Operating model

The OpenSearch domain is VPC-attached, so the wiring and ingest scripts
must run from inside the VPC. The stack provisions a small `t3.micro`
bastion EC2 instance for that. We do *not* need an SSM port-forward to
the workstation — instead we run the scripts on the bastion via
`aws ssm send-command`, which is reliable, auditable, and works from
anywhere with `aws` CLI credentials.

---

## Prerequisites

- An AWS account with an Admin-equivalent IAM principal in `us-east-1`.
- AWS CLI v2.
- Local Python 3.10+, [`uv`](https://github.com/astral-sh/uv) for fast
  virtualenv management (we use it instead of plain `pip`).
- About **\$10–15** of AWS spend if you complete the walkthrough in one
  sitting and tear down with `cleanup.sh` (most cost is the SageMaker
  endpoint while it runs — `ml.trn1.2xlarge` is ~\$1.34/hr in `us-east-1`).
- Verify the SageMaker quota:

  ```bash
  aws service-quotas list-service-quotas --service-code sagemaker --region us-east-1 \
    --query 'Quotas[?QuotaName==`ml.trn1.2xlarge for endpoint usage`].[QuotaName,Value]' \
    --output table
  ```

  You should see a value of **at least 1**. The default in `us-east-1` is `2`.

- Pick an OpenSearch admin password that meets FGAC complexity (≥12 chars,
  upper, lower, digit, symbol). Keep it handy; you'll pass it as a
  CloudFormation parameter and as an environment variable to the scripts.

## Local environment

```bash
git clone <this repo>
cd opensearch-neuron-embeddings
uv venv .venv
uv pip install --python .venv/bin/python -r scripts/requirements.txt
```

---

## 1. Deploy the stack

From the repo root:

```bash
export AWS_PROFILE=<your-profile>            # any profile with Admin in your account
export AWS_REGION=us-east-1
export STACK_NAME=neural-search-trn

aws cloudformation deploy \
  --region "$AWS_REGION" \
  --stack-name "$STACK_NAME" \
  --template-file cloudformation/stack.yml \
  --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides \
      OperatorCidr=0.0.0.0/0 \
      OpenSearchAdminPassword='REPLACE-WITH-YOUR-PASSWORD'
```

Wall-clock (measured): **~13 minutes**. OpenSearch domain creation
dominates (~12 min); the rest takes <1 min.

**You should see:** `Successfully created/updated stack - neural-search-trn`.

Capture the outputs:

```bash
aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "$STACK_NAME" \
  --query 'Stacks[0].Outputs' --output table
```

Save the password somewhere safe — `scripts/cleanup.sh` and the wiring
scripts both need it.

---

## 2. Compile the embedding model

```bash
.venv/bin/python scripts/01_compile_model.py
```

This submits a SageMaker training job that runs `compile.py` inside the
Hugging Face PyTorch Training Neuron DLC on `ml.trn1.2xlarge`. The
entrypoint calls `NeuronModelForEmbedding.export(...)` to compile
Qwen3-Embedding-0.6B for Neuron and stages the artifacts (compiled model
+ tokenizer + `code/inference.py`) under `/opt/ml/model`. SageMaker
tarballs that into `model.tar.gz` and uploads it to
`s3://${ArtifactBucketName}/models/qwen-embedding-0p6B/.../output/model.tar.gz`.

Wall-clock (measured): **~7 minutes** (most of which is downloading the
DLC image and the HF model weights into the training instance).

**You should see:** the script prints `model.tar.gz: s3://…` at the end.

> **Why we don't request the `optimum-neuron[neuronx]` extra.** That extra
> hard-pins `neuronx-cc==2.21.33363.0`, which is *newer* than the
> `neuronx-cc 2.21.18209.0` bundled in the matching HF Inference Neuron
> DLC. Optimum Neuron's runtime check refuses to load a model compiled
> with a newer compiler than the runtime, so the compile and serve
> compiler versions must match. Letting the training DLC's bundled
> `neuronx-cc` win keeps them aligned.

---

## 3. Deploy the SageMaker endpoint

```bash
.venv/bin/python scripts/02_deploy_endpoint.py
```

This creates a `SageMaker::Model` pointing at the latest `model.tar.gz`
(auto-discovered) and the HF Neuron Inference DLC, an endpoint config
for `ml.trn1.2xlarge`, and the endpoint named `qwen-embedding-trn1`. It
then runs a smoke test that posts two strings and verifies it gets back
two 1024-dim vectors.

Wall-clock (measured): **~12 minutes** (mostly endpoint container start
+ Neuron model load).

**You should see:**

```
Smoke test
  got 2 vectors of dim 1024
Endpoint qwen-embedding-trn1 is ready in us-east-1.
```

> **Why `SAGEMAKER_MODEL_SERVER_WORKERS=1`.** `trn1.2xlarge` has 1
> Trainium1 chip = 2 NeuronCores. Multi-Model-Server's default of 2
> workers per model would have each worker grab cores; the second
> would fail with `Logical Neuron Core(s) not available`. We pin to a
> single MMS worker; concurrency at the endpoint comes from request
> queueing, not parallel workers.

---

## 4. Wire OpenSearch to the SageMaker endpoint

Both this step and step 5 run on the bastion (which lives inside the VPC
and can reach the OpenSearch domain). We use `aws ssm send-command` to
invoke them — no port-forwarding required.

A helper script lives at [`scripts/run_on_bastion.sh`](scripts/run_on_bastion.sh)
that takes care of uploading the script bundle to S3, pulling it on the
bastion, installing deps, and forwarding env vars. To wire OpenSearch:

```bash
export OPENSEARCH_PASS='REPLACE-WITH-YOUR-PASSWORD'   # same as step 1
./scripts/run_on_bastion.sh 03_wire_opensearch.py
```

This:
1. Maps the `ml_full_access` backend role to the IAM role OpenSearch will
   assume to invoke SageMaker.
2. Maps the `all_access` backend role to the bastion's IAM role so the
   subsequent connector-creation calls can be SigV4-signed (and therefore
   carry an AWS principal that has `iam:PassRole` on the connector role).
3. Sets cluster settings to allow non-ML nodes to run remote-model
   operations (Amazon OpenSearch Service silently rejects most other
   `_cluster/settings` writes, which is fine — the defaults work).
4. Creates the ML connector pointing at the SageMaker runtime URL.
5. Registers and deploys the connector as a remote model in ML Commons.
6. Creates an ingest pipeline `qwen-embedding-pipeline` with a
   `text_embedding` processor.
7. Creates the `movies` k-NN index (1024-dim cosine FAISS HNSW) with the
   pipeline as its `default_pipeline`.

Wall-clock (measured): **~15 seconds** end-to-end.

**You should see:** `connector_id`, `model_id`, the index name, and a
hint to export `OS_MODEL_ID` for the next script.

---

## 5. Ingest the IMDB sample data and run sample queries

```bash
export OS_MODEL_ID='paste-the-model-id-from-step-4'
./scripts/run_on_bastion.sh 04_ingest_and_query.py
```

The script downloads the AWS workshops IMDB dataset (1499 movies),
synthesizes a `title_plus_plot` field per document, bulk-ingests in
chunks of 25 (each chunk triggers SageMaker calls via the ingest
pipeline), and runs four sample neural queries.

Wall-clock (measured): **~5 minutes** for the full 1499-doc ingest;
queries return in <1 s.

**Sample queries actually returned (live run):**

```
? 'movies about young wizards and magic schools'
   - Harry Potter and the Goblet of Fire      (2005)  score=0.8116
   - Harry Potter and the Sorcerer's Stone    (2001)  score=0.8087
   - Magic Magic                              (2013)  score=0.8069

? 'noir detective stories set in a big city'
   - Sin City                                 (2005)  score=0.8379
   - The Other Guys                           (2010)  score=0.8310
   - Evidence                                 (2013)  score=0.8218

? 'feel-good animated films for kids'
   - My Girl                                  (1991)  score=0.7946
   - Annie                                    (2014)  score=0.7908
   - Cinderella                               (2015)  score=0.7892
```

The exact titles depend on what's in the dataset. The point is that the
top hits are *semantically* relevant, not keyword matches — none of
those queries appear verbatim in the matched docs.

You can run ad-hoc queries from the bastion too:

```bash
./scripts/run_on_bastion.sh -- \
  curl -k -u "admin:$OPENSEARCH_PASS" -H 'Content-Type: application/json' \
  "https://${OS_HOST}/movies/_search" -d '{
    "size": 3,
    "_source": ["title", "year"],
    "query": {"neural": {"embedding": {"query_text": "alien invasion of Earth", "model_id": "'$OS_MODEL_ID'", "k": 3}}}
  }'
```

---

## 6. Clean up

```bash
./scripts/cleanup.sh
```

This prompts for confirmation, then deletes the SageMaker endpoint /
endpoint config / model, empties and deletes the S3 bucket, and tears
down the CloudFormation stack. The stack's VPC-cleanup Lambda handles
GuardDuty-injected resources that would otherwise block VPC delete.

---

## Troubleshooting

- **"Could not find endpoint" / `ClientError` from
  `02_deploy_endpoint.py`.** The script auto-discovers the latest
  `model.tar.gz`; if you have multiple builds, set `MODEL_ARTIFACT=…`
  explicitly.
- **Endpoint `Failed` with "PyTorch Neuron Runtime could not be
  initialized" / "Logical Neuron Core(s) not available".** Make sure
  `SAGEMAKER_MODEL_SERVER_WORKERS=1` is set on the model environment
  (the deploy script does this; if you customize, keep it). With
  `tensor_parallel_size=1` and `trn1.2xlarge` (2 cores), only one MMS
  worker can hold the chip.
- **"This neuron configuration corresponds to a model exported using
  version X of the neuronxcc compiler, but Y is installed."** The
  compile and serve container compilers must match. We achieve that by
  *not* requesting the `optimum-neuron[neuronx]` extra at compile time,
  so the bundled `neuronx-cc` in the training DLC (which matches the
  inference DLC) wins. If you change DLC versions, re-check.
- **`POST /_plugins/_ml/connectors/_create -> 403` "User: anonymous is
  not authorized to perform: iam:PassRole".** OpenSearch checks
  `iam:PassRole` against the *signing* IAM identity. If you run wiring
  via FGAC basic auth, that identity is internal-only and cannot pass
  the connector role. The wiring script handles this by mapping the
  bastion role to `all_access` and switching to SigV4 auth for the
  connector call.
- **`PUT /_cluster/settings -> 401` "payload is not allowed".** Amazon
  OpenSearch Service restricts which `_cluster/settings` keys callers
  can write. Most ML Commons settings are NOT in the allowlist, but
  AOS ships sensible defaults (SageMaker runtime is in the
  trusted-connector regex by default). The script swallows this and
  proceeds.
- **Bulk ingest times out.** The ingest pipeline runs the embedding
  call inline. Lower `BULK_CHUNK` or shorten the source field length.

## Going further

- **Bigger model:** swap the model ID and bump `--tensor_parallel_size 4`
  for `Qwen/Qwen3-Embedding-8B`. You will also need to switch the
  endpoint instance to `ml.trn1.32xlarge` or `ml.inf2.48xlarge`.
- **Asymmetric query/document encoding:** Qwen3 supports query-side
  prompts that improve retrieval. Plumb the prompt template into
  `inference.py` and pass a flag to choose query vs. document mode.
- **Endpoint autoscaling:** add a SageMaker autoscaling policy on the
  endpoint config, and remember `ml.trn1.2xlarge`'s default 2-instance
  quota when sizing.
- **Production hardening:** restrict `AmazonSageMakerFullAccess` on the
  execution role, gate OpenSearch access behind PrivateLink or a VPN,
  rotate the FGAC admin password.

---

## Repository layout

```
.
├── AGENT.md                         # Background for the coding agent
├── PLAN.md                          # Execution plan, with live-run results
├── README.md                        # This file
├── cloudformation/
│   ├── stack.yml                    # Deployable template
│   └── reference_trn_spot.yml       # User's original Trn dev EC2 template
└── scripts/
    ├── _common.py                   # Shared helpers (CFN outputs, boto session)
    ├── 01_compile_model.py          # Submits the SageMaker compile training job
    ├── 02_deploy_endpoint.py        # Creates the real-time endpoint
    ├── 03_wire_opensearch.py        # Connector, model, ingest pipeline, index
    ├── 04_ingest_and_query.py       # IMDB ingest + neural queries
    ├── run_on_bastion.sh            # Helper: ship+run scripts via SSM RunCommand
    ├── cleanup.sh                   # Tear-down
    ├── requirements.txt             # Local deps
    ├── inference/
    │   └── inference.py             # SageMaker custom handler
    └── source_dir/
        ├── compile.py               # Training-job entrypoint
        └── requirements.txt         # In-container compile deps
```
