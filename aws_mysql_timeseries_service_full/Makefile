PYTHON ?= python
RUN_DIR ?= runs/exp1
WINDOW_SAMPLES ?= 4096
BATCH_SIZE ?= 64
EPOCHS ?= 20
LEARNING_RATE ?= 3e-4
THRESHOLD ?= 0.5
PORT ?= 8080
IMAGE_NAME ?= timeseries-infer
IMAGE_TAG ?= latest
AWS_REGION ?= us-west-2
AWS_ACCOUNT_ID ?= 123456789012
ECR_REPO ?= $(IMAGE_NAME)
ECS_FAMILY ?= my-ts-infer-task
ECS_CONTAINER_NAME ?= my-ts-infer
ECS_EXEC_ROLE_ARN ?= arn:aws:iam::$(AWS_ACCOUNT_ID):role/ecsTaskExecutionRole
ECS_TASK_ROLE_ARN ?= arn:aws:iam::$(AWS_ACCOUNT_ID):role/myInferenceTaskRole
ECS_CPU ?= 1024
ECS_MEMORY ?= 2048

.PHONY: help install-train install-infer train test export serve build-infer push-ecr ecs-register sm-train-package sm-infer-package clean

help:
	@echo "Targets:"
	@echo "  install-train      Install training dependencies"
	@echo "  install-infer      Install inference dependencies"
	@echo "  train              Run GPU-friendly training"
	@echo "  test               Run evaluation on saved model"
	@echo "  export             Export TorchScript model"
	@echo "  serve              Start local inference API"
	@echo "  build-infer        Build CPU inference Docker image"
	@echo "  push-ecr           Push inference image to ECR"
	@echo "  ecs-register       Register ECS task definition"
	@echo "  sm-train-package   Build SageMaker training source archive"
	@echo "  sm-infer-package   Build SageMaker inference source archive"
	@echo "  clean              Remove build artifacts"

install-train:
	$(PYTHON) -m pip install -r requirements-train.txt
	$(PYTHON) -m pip install -e .

install-infer:
	$(PYTHON) -m pip install -r requirements-infer.txt
	$(PYTHON) -m pip install -e .

train:
	$(PYTHON) scripts/train.py --run-dir $(RUN_DIR) --window-samples $(WINDOW_SAMPLES) --batch-size $(BATCH_SIZE) --epochs $(EPOCHS) --learning-rate $(LEARNING_RATE)

test:
	$(PYTHON) scripts/test.py --run-dir $(RUN_DIR) --split test --threshold $(THRESHOLD)

export:
	$(PYTHON) scripts/export_torchscript.py --run-dir $(RUN_DIR) --out $(RUN_DIR)/artifacts/model_ts.pt

serve:
	ARTIFACT_DIR=$(RUN_DIR)/artifacts uvicorn service.app:app --host 0.0.0.0 --port $(PORT)

build-infer:
	bash scripts/build_infer_image.sh $(IMAGE_NAME) $(IMAGE_TAG)

push-ecr:
	bash scripts/push_ecr.sh $(AWS_ACCOUNT_ID) $(AWS_REGION) $(ECR_REPO) $(IMAGE_TAG)

ecs-register:
	$(PYTHON) scripts/register_task_def.py --family $(ECS_FAMILY) --container-name $(ECS_CONTAINER_NAME) --image $(AWS_ACCOUNT_ID).dkr.ecr.$(AWS_REGION).amazonaws.com/$(ECR_REPO):$(IMAGE_TAG) --execution-role-arn $(ECS_EXEC_ROLE_ARN) --task-role-arn $(ECS_TASK_ROLE_ARN) --cpu $(ECS_CPU) --memory $(ECS_MEMORY) --container-port 8080 --env-json deploy/env.ecs.example.json --template deploy/taskdef-full-template.json --region $(AWS_REGION)

sm-train-package:
	$(PYTHON) scripts/sagemaker/package_train_source.py --output build/sm_train_source.tar.gz

sm-infer-package:
	$(PYTHON) scripts/sagemaker/package_infer_source.py --output build/sm_infer_source.tar.gz

clean:
	rm -rf build dist *.egg-info
