#!/bin/bash

mkdir -p logs pids

LOG_FILE=logs/train_grpo_caption.log
PID_FILE=pids/train.pid

nohup bash -c '
cd /data2/fwh/west/examples/grpo_caption && \
export CAPTION_QA_VLLM_BASE_URL=http://127.0.0.1:8001/v1 && \
CUDA_VISIBLE_DEVICES=0,1 \
conda run --no-capture-output -n grpo \
bash run.sh \
    --run-name grpo_caption_mmau_qwen3_reward_2gpu \
    --prompt-template caption \
    --max-steps -1
' > "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"

echo "GRPO training started"
echo "PID: $(cat ${PID_FILE})"
echo "Log: ${LOG_FILE}"