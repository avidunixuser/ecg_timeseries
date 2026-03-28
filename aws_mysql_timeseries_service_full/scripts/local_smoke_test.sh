#!/usr/bin/env bash
set -euo pipefail
export ARTIFACT_DIR=${ARTIFACT_DIR:-./runs/exp1/artifacts}
uvicorn service.app:app --host 0.0.0.0 --port 8080
