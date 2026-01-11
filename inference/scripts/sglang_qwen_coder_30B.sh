MODEL_PATH="/home/lzz/models/Qwen/Qwen3-8B"
conda activate srscientist
python3 -m sglang.launch_server --model-path $MODEL_PATH \
    --tp 8 \
    --tool-call-parser qwen25 \
    --mem-fraction-static 0.85


    