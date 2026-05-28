#!/bin/bash

project_dir=$(pwd)/../../
[ ! -s west ] && ln -s $project_dir/west
[ ! -s tools ] && ln -s $project_dir/tools
export PYTHONPATH=$PYTHONPATH:$PWD


# export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
# export CUDA_VISIBLE_DEVICES="6"

# 强制 DeepSpeed 使用 conda gcc

export CC=$CONDA_PREFIX/bin/gcc
export CXX=$CONDA_PREFIX/bin/g++

# 先加 allocator 防碎片
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

num_gpus=$(echo $CUDA_VISIBLE_DEVICES | awk -F ',' '{print NF}')

# ---外部调用命令参数---
stage=train
run_name=grpo_qwen_omni_7b
prompt_template=default
# 要求训练完
max_steps=-1
save_steps=100
gradient_checkpointing=false
num_generations=4
max_completion_length=1024

# 读入调用命令，覆盖已有的参数（比如stage, run_name, prompt_template等）
. tools/parse_options.sh

if [ "${prompt_template}" == "caption" ]; then
    [ "${num_generations}" == "4" ] && num_generations=2
    [ "${max_completion_length}" == "1024" ] && max_completion_length=512
fi

# 这里不需要编译 
# deepspeed_config=conf/ds_zero1.json
deepspeed_config=conf/ds_zero3_omni.json # cpu adam 需要gcc>9来编译

dir=exp/${run_name}

model_name_or_path=${MODEL_NAME_OR_PATH:-models/Qwen2.5-Omni-7B}
mmau_train_json=${MMAU_TRAIN_JSON:-data/MMAU-qwen25omni-wrong/metadata.json}
mmau_train_audio_dir=${MMAU_TRAIN_AUDIO_DIR:-data/MMAU-qwen25omni-wrong/test-mini-audios}
mmau_hf_dataset_path=${MMAU_HF_DATASET_PATH:-data/mmau-qwen25omni-wrong-hf}

# 评测Benchmark
mmsu_hf_dataset_path=${MMSU_HF_DATASET_PATH:-data/MMSU_hf}
mmau_test_mini_data_dir=${MMAU_TEST_MINI_DATA_DIR:-data/MMAU} # This path is hardcoded in the scripts/download_mmau_test.sh.
caption_qa_base_url=${CAPTION_QA_VLLM_BASE_URL:-http://127.0.0.1:8001/v1}
caption_qa_model=${CAPTION_QA_MODEL:-Qwen3-4B-Instruct-2507}
caption_qa_max_tokens=${CAPTION_QA_MAX_TOKENS:-256}

# 准备MMAU数据
if [ $stage == "prepare" ]; then
    echo "Prepare required data and models"
    if [ ! -d ${mmau_hf_dataset_path} ]; then
        python3 scripts/prepare_mmau_hf_dataset.py \
            --data-file ${mmau_train_json} \
            --audio-dir ${mmau_train_audio_dir} \
            --output-dir ${mmau_hf_dataset_path} \
            --train-size 600
    else
        echo "MMAU HF training dataset already exists: ${mmau_hf_dataset_path}"
    fi
fi

if [ $stage == "train" ]; then
    # 分布式启动，每张卡一个进程（DDP）
    # 1. --nproc_per_node: 每个节点上使用的GPU数量，这里设置为8，表示使用8张GPU。
    # 2. --nnodes: 参与训练的节点总数，这里设置为1，表示只有一个节点参与训练。
    # 3. --node-rank: 当前节点的排名，这里设置为0，表示这是第一个也是唯一的节点。
    # 4. --master_addr: 主节点的IP地址，这里设置为127.0.0.1
    # 5. --master_port: 主节点的通信端口，这里设置为32778，确保这个端口没有被其他应用占用。
    # 6. west/bin/train_grpo.py: 训练脚本的路径。
    #     --deepspeed ${deepspeed_config}: 指定DeepSpeed配置文件的路径，这个文件包含了训练的优化设置。
    #     --model_name_or_path ${model_name_or_path}: 指定预训练模型的路径或名称。
    #     --output_dir ${dir}: 指定训练输出的目录，模型检查点和日志将保存在这里。
    #     --hf_dataset_path ${mmau_hf_dataset_path}: 指定Hugging Face格式的MMAU训练数据集路径。
    #     --run_name ${run_name}: 训练运行的名称，用于日志记录和结果区分。
    #     --template ${prompt_template}: 指定使用的提示模板，这可能影响模型的输入格式。
    #     --temperature 0.7: 设置生成文本的温度，控制生成文本的多样性。
    #     --num_generations ${num_generations}: 每个输入生成的文本数量。
    #     --max_completion_length ${max_completion_length}: 生成文本的最大长度。
    #     --use_wandb true: 启用Weights & Biases进行实验跟踪和可视化。
    #     || exit 1: 如果训练脚本返回非零状态码（表示错误），则退出整个脚本并返回状态码1。

    torchrun --nproc_per_node=${num_gpus} \
        --nnodes=1 \
        --node-rank=0 \
        --master_addr=127.0.0.1 \
        --master_port=29501 \
        west/bin/train_grpo.py \
        --deepspeed ${deepspeed_config} \
        --model_name_or_path ${model_name_or_path} \
        --output_dir ${dir} \
        --hf_dataset_path ${mmau_hf_dataset_path} \
        --run_name ${run_name} \
        --template ${prompt_template} \
        --temperature 0.7 \
        --num_generations ${num_generations} \
        --max_completion_length ${max_completion_length} \
        --save_steps ${save_steps} \
        --max_steps ${max_steps} \
        --gradient_checkpointing ${gradient_checkpointing} \
        --use_wandb false || exit 1
fi

export VLLM_WORKER_MULTIPROC_METHOD=spawn
if [ $stage == "mmau" ]; then
    # For Qwen2_audio we need to restrict the audio duration to 30 seconds.
    # max_audio_duration_in_seconds=30
    iters=(100)
    batch_size=1
    for iter in ${iters[*]}; do
        model_dir=${dir}/checkpoint-${iter}
        out_dir=${dir}/mmau_test_mini_checkpoint_${iter}_template_${prompt_template}

        python3 west/bin/decode_mmau.py \
        --model_path ${model_dir} \
        --data_file ${mmau_test_mini_data_dir}/mmau-test-mini.json \
        --audio_dir ${mmau_test_mini_data_dir} \
        --out_file ${out_dir}/res_mmau_mini.json \
        --template ${prompt_template} \
        --max_audio_duration_in_seconds 30 \
        --caption_qa_base_url ${caption_qa_base_url} \
        --caption_qa_model ${caption_qa_model} \
        --caption_qa_max_tokens ${caption_qa_max_tokens} \
        --batch_size ${batch_size} || exit 1

        python3 ${mmau_test_mini_data_dir}/evaluation.py \
        --input ${out_dir}/res_mmau_mini.json \
        > ${out_dir}/eval_mmau_mini.txt || exit 1
    done
fi

if [ $stage == "mmsu" ]; then
    iters=(100)
    batch_size=32
    # batch_size=1
    # For Qwen2_audio we need to restrict the audio duration to 30 seconds.
    # --max_audio_duration_in_seconds 30
    for iter in ${iters[*]}; do
        model_dir=${dir}/checkpoint-${iter}
        out_dir=${dir}/mmsu_checkpoint_${iter}_vllm_template_${prompt_template}
        python3 west/bin/decode_mmsu.py \
        --model_path ${model_dir} \
        --hf_dataset_path ${mmsu_hf_dataset_path} \
        --out_file ${out_dir}/res_mmsu.json \
        --template ${prompt_template} --force \
        --max_audio_duration_in_seconds 30 \
        --caption_qa_base_url ${caption_qa_base_url} \
        --caption_qa_model ${caption_qa_model} \
        --caption_qa_max_tokens ${caption_qa_max_tokens} \
        --batch_size ${batch_size} || exit 1
    done
fi
