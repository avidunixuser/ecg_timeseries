#!/usr/bin/env bash
set -euo pipefail
ACCOUNT_ID=${1:?aws account id required}
REGION=${2:?aws region required}
REPO_NAME=${3:?repo name required}
IMAGE_TAG=${4:-latest}
LOCAL_IMAGE=${REPO_NAME}:${IMAGE_TAG}
ECR_URI=${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/${REPO_NAME}:${IMAGE_TAG}
aws ecr describe-repositories --repository-names ${REPO_NAME} --region ${REGION} >/dev/null 2>&1 || aws ecr create-repository --repository-name ${REPO_NAME} --region ${REGION} >/dev/null
aws ecr get-login-password --region ${REGION} | docker login --username AWS --password-stdin ${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com
docker tag ${LOCAL_IMAGE} ${ECR_URI}
docker push ${ECR_URI}
echo ${ECR_URI}
