CUDA_VISIBLE_DEVICES=1 stage=mmau bash run.sh \
  --run-name grpo_caption_mmau_full_g16_e3 \
  --prompt_template caption \
  --eval_iters "501" \
  > exp/grpo_caption_mmau_full_g16_e3/checkpoint-501/eval.log 2>&1 &