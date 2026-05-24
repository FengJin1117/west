# 

CUDA_VISIBLE_DEVICES=6 bash run.sh --stage train 2>&1 --run_name v1_grpo_qwen_omni_7b | tee logs/train_v1.log

# 训练足2个2 epoch，全部数据

```
CUDA_VISIBLE_DEVICES=5 bash run.sh \
  --stage train \
  --max_steps -1 \
  --run_name 2epoch_grpo_qwen_omni_7b \
  --save_steps 400 \
   > logs/train_2epoch.log 2>&1 &
```