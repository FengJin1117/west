#!/bin/bash

mkdir -p logs pids

LOG_FILE=logs/train_grpo_caption_mmau_full_supervisor.log
PID_FILE=pids/train.pid
TMUX_SESSION=grpo_caption_train

if [ -e "${LOG_FILE}" ]; then
    mv "${LOG_FILE}" "${LOG_FILE}.$(date +%Y%m%d_%H%M%S)"
fi

if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
    echo "GRPO training tmux session already exists: ${TMUX_SESSION}"
    exit 1
fi

tmux new-session -d -s "${TMUX_SESSION}" "cd /data2/fwh/west/examples/grpo_caption && \
exec env CUDA_VISIBLE_DEVICES=4,5,6 \
bash scripts/train_mmau_full_supervisor.sh \
> '${LOG_FILE}' 2>&1"

tmux display-message -p -t "${TMUX_SESSION}" "#{pane_pid}" > "${PID_FILE}"

echo "GRPO training started"
echo "PID: $(cat ${PID_FILE})"
echo "Log: ${LOG_FILE}"
echo "tmux: ${TMUX_SESSION}"
