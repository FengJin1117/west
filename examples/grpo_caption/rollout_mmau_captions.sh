#!/bin/bash
set -euo pipefail

project_dir=$(pwd)/../../
[ ! -s west ] && ln -s "${project_dir}/west"
export PYTHONPATH="${PYTHONPATH:-}:$PWD"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "Set CUDA_VISIBLE_DEVICES to the GPU(s) for Qwen2.5-Omni rollout. GPU 7 is reserved for Qwen3." >&2
    exit 1
fi
case ",${CUDA_VISIBLE_DEVICES}," in
    *,7,*)
        echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} includes GPU 7, which is reserved for the Qwen3 service." >&2
        exit 1
        ;;
esac

model_name_or_path=${MODEL_NAME_OR_PATH:-models/Qwen2.5-Omni-7B}
mmau_data_file=${MMAU_DATA_FILE:-data/MMAU/mmau-test-mini.json}
mmau_audio_dir=${MMAU_AUDIO_DIR:-data/MMAU}
out_file=${OUT_FILE:-exp/hf_origin_qwen2_5_omni_7b/mmau_caption_rollout_16.json}
batch_size=${BATCH_SIZE:-1}
tensor_parallel_size=${TENSOR_PARALLEL_SIZE:-1}
num_generations=${NUM_GENERATIONS:-16}
temperature=${TEMPERATURE:-0.7}
top_p=${TOP_P:-1.0}
max_new_tokens=${MAX_NEW_TOKENS:-512}
qa_workers=${QA_WORKERS:-32}
caption_qa_base_url=${CAPTION_QA_VLLM_BASE_URL:-http://127.0.0.1:8001/v1}
caption_qa_model=${CAPTION_QA_MODEL:-Qwen3-4B-Instruct-2507}

conda run --no-capture-output -n vllm \
    python3 west/bin/rollout_mmau_captions.py \
    --model_path "${model_name_or_path}" \
    --data_file "${mmau_data_file}" \
    --audio_dir "${mmau_audio_dir}" \
    --out_file "${out_file}" \
    --batch_size "${batch_size}" \
    --tensor_parallel_size "${tensor_parallel_size}" \
    --num_generations "${num_generations}" \
    --temperature "${temperature}" \
    --top_p "${top_p}" \
    --max_new_tokens "${max_new_tokens}" \
    --qa_workers "${qa_workers}" \
    --caption_qa_base_url "${caption_qa_base_url}" \
    --caption_qa_model "${caption_qa_model}" \
    "$@"
