#!/usr/bin/env bash
set -euo pipefail
IMAGE_NAME=${1:-timeseries-infer}
IMAGE_TAG=${2:-latest}
docker build -f docker/Dockerfile.infer -t ${IMAGE_NAME}:${IMAGE_TAG} .
echo "Built ${IMAGE_NAME}:${IMAGE_TAG}"
