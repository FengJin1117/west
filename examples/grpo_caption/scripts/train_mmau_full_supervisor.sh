#!/bin/bash
set -euo pipefail

cd /data2/fwh/west/examples/grpo_caption
mkdir -p logs pids

export CAPTION_QA_VLLM_BASE_URL=${CAPTION_QA_VLLM_BASE_URL:-http://127.0.0.1:8001/v1}
export CAPTION_QA_MODEL=${CAPTION_QA_MODEL:-Qwen3-4B-Instruct-2507}
export MMAU_TRAIN_JSON=${MMAU_TRAIN_JSON:-data/MMAU/mmau-test-mini.json}
export MMAU_TRAIN_AUDIO_DIR=${MMAU_TRAIN_AUDIO_DIR:-data/MMAU/test-mini-audios}
export MMAU_HF_DATASET_PATH=${MMAU_HF_DATASET_PATH:-data/mmau-test-mini-full-hf}
export MMAU_TRAIN_SIZE=${MMAU_TRAIN_SIZE:-1000}
export MMAU_VALIDATION_SIZE=${MMAU_VALIDATION_SIZE:-100}
export MMAU_VALIDATION_OVERLAP=${MMAU_VALIDATION_OVERLAP:-true}
export MMAU_NORMALIZED_AUDIO_DIR=${MMAU_NORMALIZED_AUDIO_DIR:-data/MMAU/test-mini-audios-normalized}
export MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-Omni-7B}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6}

num_train_epochs=${NUM_TRAIN_EPOCHS:-3}
generations=${NUM_GENERATIONS_FALLBACK:-"16 12 8 4"}

qwen3_healthy=false
for attempt in $(seq 1 30); do
    if python3 - 2>/dev/null <<'PY'
import json
import os
import urllib.request

base_url = os.environ["CAPTION_QA_VLLM_BASE_URL"].rstrip("/")
model_name = os.environ["CAPTION_QA_MODEL"]
with urllib.request.urlopen(f"{base_url}/models", timeout=10) as response:
    payload = json.load(response)
model_ids = [item.get("id") for item in payload.get("data", [])]
if model_name not in model_ids:
    raise RuntimeError(f"{model_name!r} is not exposed by {base_url}; available models: {model_ids}")
print(f"Qwen3 service healthy: {base_url}, model={model_name}")
PY
    then
        qwen3_healthy=true
        break
    fi
    echo "Waiting for Qwen3 service (${attempt}/30)..."
    sleep 2
done
if [ "${qwen3_healthy}" != "true" ]; then
    echo "Qwen3 vLLM service health check failed." >&2
    exit 1
fi

if [ ! -d "${MMAU_HF_DATASET_PATH}" ]; then
    echo "Preparing full MMAU HF dataset: ${MMAU_HF_DATASET_PATH}"
    conda run --no-capture-output -n grpo \
        env stage=prepare bash run.sh
else
    echo "Using existing MMAU HF dataset: ${MMAU_HF_DATASET_PATH}"
fi

for num_generations in ${generations}; do
    run_name="grpo_caption_mmau_full_g${num_generations}_e${num_train_epochs}"
    attempt_log="logs/train_${run_name}.log"
    if [ -e "${attempt_log}" ] || [ -e "exp/${run_name}" ]; then
        echo "Refusing to overwrite existing attempt artifacts for ${run_name}." >&2
        exit 1
    fi

    echo "Starting ${run_name}: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
    set +e
    conda run --no-capture-output -n grpo \
        env stage=train bash run.sh \
        --run-name "${run_name}" \
        --prompt-template caption \
        --max-steps -1 \
        --num-train-epochs "${num_train_epochs}" \
        --num-generations "${num_generations}" \
        --max-completion-length 512 \
        --save-steps 100 \
        --gradient-checkpointing true \
        > "${attempt_log}" 2>&1
    status=$?
    set -e

    if [ "${status}" -eq 0 ]; then
        echo "Training completed successfully: ${run_name}"
        exit 0
    fi

    if rg -qi "CUDA out of memory|torch\\.OutOfMemoryError|out of memory" "${attempt_log}"; then
        echo "${run_name} hit CUDA OOM; retrying with fewer generations."
        continue
    fi

    echo "${run_name} failed with a non-OOM error. Inspect ${attempt_log}." >&2
    exit "${status}"
done

echo "All num_generations attempts failed with CUDA OOM." >&2
exit 1
