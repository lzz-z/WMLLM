#!/usr/bin/env bash
set -euo pipefail
set -x

PROJECT_ROOT="/home/lzz/WMLLM"
CONFIG_PATH="$PROJECT_ROOT/inference/evolution/config_local.yaml"

LOG_DIR="$PROJECT_ROOT/outputs/evolution/logs"
mkdir -p "$LOG_DIR"

TIMESTAMP=$(TZ='UTC-8' date +'%Y%m%d_%H%M%S')
LOG_FILE="$LOG_DIR/local_run_${TIMESTAMP}.log"

cd "$PROJECT_ROOT"
echo "--- Starting local evolution run at $(TZ='UTC-8' date) ---" | tee -a "$LOG_FILE"

PYTHON_CMD=(
    python -m inference.evolution.main
    --config "$CONFIG_PATH"
)

"${PYTHON_CMD[@]}" 2>&1 | tee -a "$LOG_FILE"

echo "--- Finished local evolution run at $(TZ='UTC-8' date) ---" | tee -a "$LOG_FILE"

