#!/bin/bash

mkdir -p logs pids

LOG_FILE=logs/vllm_qwen3.log
PID_FILE=pids/vllm.pid
TMUX_SESSION=vllm_qwen3

if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
    echo "vLLM tmux session already exists: ${TMUX_SESSION}"
    exit 1
fi

tmux new-session -d -s "${TMUX_SESSION}" "exec env \
CUDA_VISIBLE_DEVICES=7 \
VLLM_USE_MODELSCOPE=true \
conda run --no-capture-output -n vllm \
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
    --host 127.0.0.1 \
    --port 8001 \
    --max-model-len 32768 \
    --served-model-name Qwen3-4B-Instruct-2507 \
    --disable-log-requests \
    > '${LOG_FILE}' 2>&1"

tmux display-message -p -t "${TMUX_SESSION}" "#{pane_pid}" > "${PID_FILE}"

echo "vLLM started"
echo "PID: $(cat ${PID_FILE})"
echo "Log: ${LOG_FILE}"
echo "tmux: ${TMUX_SESSION}"
