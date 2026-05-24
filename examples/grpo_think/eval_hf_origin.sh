#!/bin/bash
set -e

project_dir=$(pwd)/../../
[ ! -s west ] && ln -s $project_dir/west
[ ! -s tools ] && ln -s $project_dir/tools
export PYTHONPATH=$PYTHONPATH:$PWD

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-6}
export VLLM_WORKER_MULTIPROC_METHOD=spawn

stage=${stage:-mmau}
model_name_or_path=${MODEL_NAME_OR_PATH:-models/Qwen2.5-Omni-7B}
prompt_template=${prompt_template:-default}

mmsu_hf_dataset_path=${MMSU_HF_DATASET_PATH:-data/MMSU_hf}
mmau_test_mini_data_dir=${MMAU_TEST_MINI_DATA_DIR:-data/MMAU}

out_root=exp/hf_origin_qwen2_5_omni_7b
mkdir -p ${out_root}

if [ "$stage" == "mmau" ]; then
    batch_size=${batch_size:-1}
    out_dir=${out_root}/mmau_test_mini_template_${prompt_template}
    mkdir -p ${out_dir}

    python3 west/bin/decode_mmau.py \
        --model_path ${model_name_or_path} \
        --data_file ${mmau_test_mini_data_dir}/mmau-test-mini.json \
        --audio_dir ${mmau_test_mini_data_dir} \
        --out_file ${out_dir}/res_mmau_mini.json \
        --template ${prompt_template} \
        --max_audio_duration_in_seconds 30 \
        --batch_size ${batch_size}

    python3 ${mmau_test_mini_data_dir}/evaluation.py \
        --input ${out_dir}/res_mmau_mini.json \
        > ${out_dir}/eval_mmau_mini.txt

    cat ${out_dir}/eval_mmau_mini.txt
fi

if [ "$stage" == "mmsu" ]; then
    batch_size=${batch_size:-1}
    out_dir=${out_root}/mmsu_vllm_template_${prompt_template}
    mkdir -p ${out_dir}

    python3 west/bin/decode_mmsu.py \
        --model_path ${model_name_or_path} \
        --hf_dataset_path ${mmsu_hf_dataset_path} \
        --out_file ${out_dir}/res_mmsu.json \
        --template ${prompt_template} \
        --force \
        --max_audio_duration_in_seconds 30 \
        --batch_size ${batch_size}
fi

CUDA_VISIBLE_DEVICES=7 stage=mmsu bash eval_hf_origin.sh > logs/hf_origin_mmsu.log 2>&1 &
