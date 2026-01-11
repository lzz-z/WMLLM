#!/usr/bin/env bash

# Continuous runner for the local LLM evolutionary workflow.
# 会不断调用 run_local.sh，尽量保持 GPU 持续有任务。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_SCRIPT="$SCRIPT_DIR/run_local.sh"

if [[ ! -x "$TARGET_SCRIPT" ]]; then
    echo "未找到可执行的目标脚本：$TARGET_SCRIPT" >&2
    exit 1
fi

trap 'echo; echo "收到停止信号，结束循环。" >&2; exit 0' SIGINT SIGTERM

run_id=0
while true; do
    ((++run_id))
    echo "========== 第 ${run_id} 轮本地进化任务 =========="
    set +e
    bash "$TARGET_SCRIPT"
    status=$?
    set -e
    if [[ $status -ne 0 ]]; then
        echo "第 ${run_id} 轮执行失败（退出码 $status），立即重试。" >&2
    else
        echo "第 ${run_id} 轮执行完成，马上开始下一轮。"
    fi
done

