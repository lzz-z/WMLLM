set -x

PARQUET_FILE_PATH="/home/lzz/WMLLM/inference/data/mollm_sample.json"
OUTPUT_JSON_PATH="./output/mollm_demo/qwen3-8b_run.json"
MODEL_PATH="/home/lzz/models/Qwen/Qwen3-8B"

MODEL_URL="http://0.0.0.0:30000/v1"
SANDBOX_URLS=()


MAPE_THRESHOLD=0.0
NUM_TURNS=10
MAX_ASSISTANT_TURNS=20
TOP_K=1
SOURCE=()


cd inference/


TIMESTAMP=$(TZ='UTC-8' date +'%Y%m%d_%H%M%S')


BASENAME=$(basename "$OUTPUT_JSON_PATH" .json)

# 3. Get the output directory and replace "output" with "log"
OUTPUT_DIR=$(dirname "$OUTPUT_JSON_PATH")
LOG_DIR="${OUTPUT_DIR/output/log}"

# 4. Construct the full log file path
LOG_FILE="${LOG_DIR}/${BASENAME}_${TIMESTAMP}.log"
TIMESTAMPED_OUTPUT="${OUTPUT_DIR}/${BASENAME}_${TIMESTAMP}.json"

# 5. Create the log and output directories if they don't exist
mkdir -p "$LOG_DIR"
mkdir -p "$OUTPUT_DIR"



mkdir -p "$(dirname "$OUTPUT_JSON_PATH")"
echo "--- Starting main.py execution at $(TZ='UTC-8' date) ---" | tee -a "$LOG_FILE"

ARGS=(
    python main.py
    --model-name "$MODEL_PATH"
    --model-url "$MODEL_URL"
    --parquet-file-path "$PARQUET_FILE_PATH"
    --mape-threshold "$MAPE_THRESHOLD"
    --num-turns "$NUM_TURNS"
    --max-assistant-turns "$MAX_ASSISTANT_TURNS"
    --top-k "$TOP_K"
    --output-json-path "$TIMESTAMPED_OUTPUT"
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

# 复制一份标准命名的结果文件，方便后续查看最新输出
cp "$TIMESTAMPED_OUTPUT" "$OUTPUT_JSON_PATH"
