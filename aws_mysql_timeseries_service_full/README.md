# AWS MySQL Time-Series ML Service

A production-oriented reference implementation for training a **multi-label time-series classifier** from **MySQL** and serving **CPU inference** behind a REST endpoint.

This codebase is intentionally structured for **clarity, reuse, and low repetition**:

- **Training** and **testing** are in **separate files**.
- Shared code lives in reusable modules under `src/app_core/`.
- Training is designed for **GPU**.
- Inference is designed for **CPU**.
- Deployment scripts are included for **AWS ECR + ECS Fargate** and **SageMaker**.
- A **Makefile** is included to simplify common local and deployment workflows.

> Assumption: the dataset has **one row per sample** and each sample can have **multiple labels**. Labels are stored as a JSON array (for example: `["AF", "PVC"]`). Signal is stored as JSON as either a single list (single lead) or list of lists (multi-lead).

---

## 1) Recommended AWS strategy

### Best default strategy
- **Train on GPU** (EC2 GPU or SageMaker training).
- **Serve inference on CPU** (ECS Fargate or SageMaker endpoint).

### Why this is usually the best trade-off
- Model training benefits heavily from GPUs.
- Most online inference workloads for compact CNN/LSTM models are cheaper and simpler on CPU.
- CPU inference is easier to scale horizontally and is usually enough unless you have strict ultra-low latency or very high throughput.

### Recommended deployment choice
If you want a pragmatic and maintainable pattern:

- **Training:** GPU container on EC2 / Batch / SageMaker
- **Artifacts:** Save to S3
- **Inference:** FastAPI container on **ECS Fargate (CPU)** behind an **Application Load Balancer**

For teams already standardized on SageMaker, this repo also includes helper scripts for training job launch and endpoint creation.

---

## 2) Repository structure

```text
aws_mysql_timeseries_service_full/
├── README.md
├── Makefile
├── pyproject.toml
├── requirements-train.txt
├── requirements-infer.txt
├── .env.example
├── docker/
│   ├── Dockerfile.train
│   └── Dockerfile.infer
├── scripts/
│   ├── train.py
│   ├── test.py
│   ├── export_torchscript.py
│   ├── local_smoke_test.sh
│   ├── build_infer_image.sh
│   ├── push_ecr.sh
│   ├── register_task_def.py
│   ├── deploy_ecs_service.py
│   └── sagemaker/
│       ├── package_train_source.py
│       ├── package_infer_source.py
│       ├── launch_training_job.py
│       ├── create_model.py
│       └── create_endpoint.py
├── service/
│   └── app.py
├── deploy/
│   ├── taskdef-template.json
│   ├── taskdef-full-template.json
│   └── env.ecs.example.json
└── src/
    └── app_core/
        ├── __init__.py
        ├── config.py
        ├── db.py
        ├── schema.py
        ├── data.py
        ├── model.py
        ├── metrics.py
        ├── train_utils.py
        ├── inference.py
        └── artifacts.py
```

---

## 3) Data model assumptions

### MySQL table
Assume one row per sample:

```sql
CREATE TABLE timeseries_samples (
    sample_id BIGINT PRIMARY KEY,
    split ENUM('train', 'val', 'test') NOT NULL,
    fs_hz INT NOT NULL,
    signal_json LONGTEXT NOT NULL,
    labels_json JSON NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### Example rows
#### Single lead sample
```json
{
  "sample_id": 1,
  "split": "train",
  "fs_hz": 500,
  "signal_json": [0.01, 0.02, 0.03, 0.01],
  "labels_json": ["AF", "PVC"]
}
```

#### Multi-lead sample
```json
{
  "sample_id": 2,
  "split": "train",
  "fs_hz": 500,
  "signal_json": [[0.1, 0.2, 0.3], [0.2, 0.1, 0.0]],
  "labels_json": ["AF"]
}
```

---

## 4) Local setup

### Create environment file
```bash
cp .env.example .env
```

### Train environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-train.txt
pip install -e .
```

### Inference environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-infer.txt
pip install -e .
```

---

## 5) Environment variables

Populate `.env`:

```env
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=changeme
MYSQL_DB=mlops
MYSQL_TABLE=timeseries_samples
ARTIFACT_DIR=./runs/exp1/artifacts
MODEL_THRESHOLD=0.5
AWS_REGION=us-west-2
S3_ARTIFACT_URI=
```

---

## 6) Training

```bash
python scripts/train.py   --run-dir runs/exp1   --window-samples 4096   --batch-size 64   --epochs 20   --learning-rate 3e-4
```

Artifacts created under `runs/exp1/artifacts/`:
- `model_state.pt`
- `label_binarizer.pkl`
- `train_config.json`
- `training_summary.json`

---

## 7) Testing / evaluation

```bash
python scripts/test.py --run-dir runs/exp1 --split test --threshold 0.5
```

---

## 8) Exporting for CPU inference

```bash
python scripts/export_torchscript.py --run-dir runs/exp1 --out runs/exp1/artifacts/model_ts.pt
```

---

## 9) Inference API

```bash
export ARTIFACT_DIR=./runs/exp1/artifacts
uvicorn service.app:app --host 0.0.0.0 --port 8080
```

Endpoints:
- `GET /health`
- `POST /predict`

Sample request:
```bash
curl -X POST http://localhost:8080/predict   -H 'Content-Type: application/json'   -d '{"fs_hz":500,"signal":[[0.1,0.2,0.3],[0.2,0.1,0.0]],"threshold":0.5}'
```

---

## 10) Makefile shortcuts

```bash
make install-train
make train RUN_DIR=runs/exp1 EPOCHS=20
make test RUN_DIR=runs/exp1 THRESHOLD=0.5
make export RUN_DIR=runs/exp1
make serve RUN_DIR=runs/exp1 PORT=8080
make build-infer IMAGE_NAME=my-ts-infer IMAGE_TAG=latest
make push-ecr AWS_ACCOUNT_ID=123456789012 AWS_REGION=us-west-2 ECR_REPO=my-ts-infer IMAGE_TAG=latest
make ecs-register AWS_ACCOUNT_ID=123456789012 AWS_REGION=us-west-2 ECR_REPO=my-ts-infer IMAGE_TAG=latest
make sm-train-package
make sm-infer-package
```

---

## 11) ECS deployment workflow

### Build inference image
```bash
bash scripts/build_infer_image.sh my-ts-infer latest
```

### Push to ECR
```bash
bash scripts/push_ecr.sh 123456789012 us-west-2 my-ts-infer latest
```

### Register ECS task definition
```bash
python scripts/register_task_def.py   --family my-ts-infer-task   --container-name my-ts-infer   --image 123456789012.dkr.ecr.us-west-2.amazonaws.com/my-ts-infer:latest   --execution-role-arn arn:aws:iam::123456789012:role/ecsTaskExecutionRole   --task-role-arn arn:aws:iam::123456789012:role/myInferenceTaskRole   --cpu 1024   --memory 2048   --container-port 8080   --env-json deploy/env.ecs.example.json   --template deploy/taskdef-full-template.json   --region us-west-2
```

### Create/update ECS service
```bash
python scripts/deploy_ecs_service.py   --cluster my-ecs-cluster   --service my-ts-infer-svc   --task-definition my-ts-infer-task   --subnets subnet-aaa subnet-bbb   --security-groups sg-12345678   --target-group-arn arn:aws:elasticloadbalancing:us-west-2:123456789012:targetgroup/mytg/abc123   --container-name my-ts-infer   --container-port 8080   --desired-count 2
```

---

## 12) SageMaker scripts

### Package local training source
```bash
python scripts/sagemaker/package_train_source.py --output build/sm_train_source.tar.gz
```

### Launch training job
```bash
python scripts/sagemaker/launch_training_job.py   --job-name ts-train-001   --role-arn arn:aws:iam::123456789012:role/SageMakerExecutionRole   --image-uri 123456789012.dkr.ecr.us-west-2.amazonaws.com/ts-train:latest   --instance-type ml.g4dn.xlarge   --instance-count 1   --source-dir-s3 s3://my-bucket/source/sm_train_source.tar.gz   --output-s3 s3://my-bucket/output/
```

### Create model + endpoint
```bash
python scripts/sagemaker/create_model.py   --model-name ts-model-001   --execution-role-arn arn:aws:iam::123456789012:role/SageMakerExecutionRole   --image-uri 123456789012.dkr.ecr.us-west-2.amazonaws.com/ts-infer:latest   --model-data-url s3://my-bucket/output/model.tar.gz

python scripts/sagemaker/create_endpoint.py   --model-name ts-model-001   --endpoint-config-name ts-config-001   --endpoint-name ts-endpoint   --instance-type ml.m5.large   --initial-instance-count 1
```

---

## 13) Security recommendations

- Do not hardcode MySQL passwords in images.
- Use AWS Secrets Manager or SSM Parameter Store.
- Place ECS tasks or SageMaker endpoints in private networking where appropriate.
- Version model artifacts in S3.


---

## 14) New additions in final package

### Batch inference endpoint
The API now includes:
- `POST /predict-batch`

Request shape:
```json
{
  "items": [
    {"fs_hz": 500, "signal": [0.1, 0.2, 0.3], "threshold": 0.5},
    {"fs_hz": 500, "signal": [[0.1, 0.2], [0.2, 0.1]], "threshold": 0.5}
  ]
}
```

Response shape:
```json
{
  "predictions": [
    {"labels": ["AF"], "scores": {"AF": 0.91, "PVC": 0.08}, "threshold": 0.5},
    {"labels": [], "scores": {"AF": 0.12, "PVC": 0.06}, "threshold": 0.5}
  ]
}
```

### SageMaker native inference handler
A SageMaker-native handler is included at:
- `scripts/sagemaker/inference.py`

It provides:
- `model_fn`
- `input_fn`
- `predict_fn`
- `output_fn`

and supports both single and batch prediction payloads.

### Terraform
A `terraform/` folder is included for:
- ECR
- ECS Fargate
- ALB
- CloudWatch Logs

Files:
- `terraform/providers.tf`
- `terraform/variables.tf`
- `terraform/main.tf`
- `terraform/outputs.tf`
- `terraform/terraform.tfvars.example`

### CDK (Python)
A `cdk/` folder is included for a Python-based AWS CDK deployment stack that provisions:
- ECR repository
- ECS Fargate service
- ALB
- CloudWatch logs

Key files:
- `cdk/app.py`
- `cdk/app_stack.py`
- `cdk/requirements.txt`
- `cdk/cdk.json`
