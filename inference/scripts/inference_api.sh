#!/usr/bin/env bash
set -euo pipefail
set -x

# 输入数据与输出目录
PARQUET_FILE_PATH="/home/lzz/WMLLM/inference/data/mollm_sample.json"
OUTPUT_JSON_PATH="./output/mollm_demo/qwen3-8b_api_run.json"

# 远程 LLM API 配置（参考 MOLLM/model/LLM.py 的 proxy_chat 设定）
MODEL_SPEC="zhongzhuan,qwen3-max"  # 可改为 zhongzhuan,gemini-2.5-flash-nothinking 等
BASE_URL="http://35.220.164.252:3888/v1"
API_KEY="sk-bULLNHiqJcrtpEmJNUvlaWCjzJdXxggy2yoNdfb9PdoercQW"

# 若 MODEL_SPEC 为“前缀,实际模型”形式，则仅向 API 传递逗号后的真实模型 ID
if [[ "$MODEL_SPEC" == *,* ]]; then
    MODEL_NAME="${MODEL_SPEC##*,}"
else
    MODEL_NAME="$MODEL_SPEC"
fi

# 可选：沙箱执行端点
SANDBOX_URLS=()

# 其余推理参数与 inference.sh 保持一致
MAPE_THRESHOLD=0.0
NUM_TURNS=10
MAX_ASSISTANT_TURNS=20
TOP_K=1
SOURCE=()

if [[ -z "${API_KEY}" || "${API_KEY}" == "REPLACE_WITH_REAL_KEY" ]]; then
    echo "请在脚本内设置有效的 API_KEY 后再运行。" >&2
    exit 1
fi

cd /home/lzz/WMLLM/inference/

TIMESTAMP=$(TZ='UTC-8' date +'%Y%m%d_%H%M%S')
BASENAME=$(basename "$OUTPUT_JSON_PATH" .json)
OUTPUT_DIR=$(dirname "$OUTPUT_JSON_PATH")
LOG_DIR="${OUTPUT_DIR/output/log}"

LOG_FILE="${LOG_DIR}/${BASENAME}_${TIMESTAMP}.log"
TIMESTAMPED_OUTPUT="${OUTPUT_DIR}/${BASENAME}_${TIMESTAMP}.json"

mkdir -p "$LOG_DIR"
mkdir -p "$OUTPUT_DIR"
mkdir -p "$(dirname "$OUTPUT_JSON_PATH")"

echo "--- Starting main.py execution at $(TZ='UTC-8' date) ---" | tee -a "$LOG_FILE"

ARGS=(
    python main.py
    --model-name "$MODEL_NAME"
    --model-url "$BASE_URL"
    --parquet-file-path "$PARQUET_FILE_PATH"
    --mape-threshold "$MAPE_THRESHOLD"
    --num-turns "$NUM_TURNS"
    --max-assistant-turns "$MAX_ASSISTANT_TURNS"
    --top-k "$TOP_K"
    --output-json-path "$TIMESTAMPED_OUTPUT"
    --api_key "$API_KEY"
)

if [ ${#SOURCE[@]} -gt 0 ]; then
    ARGS+=(--source "${SOURCE[@]}")
fi

if [ ${#SANDBOX_URLS[@]} -gt 0 ]; then
    ARGS+=(--sandbox-urls "${SANDBOX_URLS[@]}")
fi

"${ARGS[@]}" 2>&1 | tee /tmp/__inference_stdout.log
cat /tmp/__inference_stdout.log | tee "$LOG_FILE"
rm -f /tmp/__inference_stdout.log

echo "--- Finished main.py execution at $(TZ='UTC-8' date) ---" | tee -a "$LOG_FILE"

cp "$TIMESTAMPED_OUTPUT" "$OUTPUT_JSON_PATH"

