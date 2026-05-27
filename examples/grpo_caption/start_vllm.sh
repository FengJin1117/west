#!/bin/bash

mkdir -p logs pids

LOG_FILE=logs/vllm_qwen3.log
PID_FILE=pids/vllm.pid

nohup bash -c '
CUDA_VISIBLE_DEVICES=6 \
VLLM_USE_MODELSCOPE=true \
conda run --no-capture-output -n vllm \
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
    --host 127.0.0.1 \
    --port 8001 \
    --max-model-len 32768 \
    --served-model-name Qwen3-4B-Instruct-2507 \
    --disable-log-requests
' > "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"

echo "vLLM started"
echo "PID: $(cat ${PID_FILE})"
echo "Log: ${LOG_FILE}"