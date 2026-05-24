#!/bin/bash

# Continue training from the checkpoint-200 model weights.
# This is not a strict Trainer/DeepSpeed optimizer-state resume.
# The symlink name keeps train_grpo.py on the Qwen2.5-Omni loading branch.
ckpt_dir=exp/Qwen2.5-Omni-7B-think_grpo_qwen_omni_7b_checkpoint-200
[ ! -e ${ckpt_dir} ] && ln -s think_grpo_qwen_omni_7b/checkpoint-200 ${ckpt_dir}
export MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-${ckpt_dir}}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4} bash run.sh \
  --stage train \
  --run_name think_grpo_qwen_omni_7b_continue_from_200 \
  --prompt_template think \
  --save_steps 200
