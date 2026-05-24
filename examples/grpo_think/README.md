# 🔥TODO

- github备份

# 数据准备

bash run.sh --stage prepare

给出后台运行，输出日志的版本：
```
bash run.sh --stage prepare > prepare.log 2>&1 &
```

单独下载AVQA数据集：
huggingface-cli download gijs/avqa-processed \
  --local-dir data/avqa-processed \
  --repo-type dataset

后台日志版本：
```bash
hf download gijs/avqa-processed \
  --local-dir data/avqa-processed \
  --repo-type dataset > avqa_download.log 2>&1 &
```

# 🔥训练

bash run.sh --stage train

给出后台运行，输出日志的版本：
```
CUDA_VISIBLE_DEVICES=6 bash run.sh --stage train > logs/train.log 2>&1 &
```

## ⚡加速训练

```
CUDA_VISIBLE_DEVICES=6 bash run.sh \
  --stage train \
  --run_name think_grpo_qwen_omni_7b \
  --prompt_template think \
  --save_steps 200 \
   > logs/train_think.log 2>&1 &
```

## think版本



# ❄️推理
CUDA_VISIBLE_DEVICES=6 bash run.sh --stage mmau > logs/mmau.log 2>&1 &

CUDA_VISIBLE_DEVICES=5 bash run.sh --stage mmsu > logs/mmsu.log 2>&1 &

CUDA_VISIBLE_DEVICES=6 bash eval_hf_origin.sh --stage mmsu > logs/hf_origin_mmsu.log 2>&1 &

## 一些报错

你当前 GCC < 9，导致 DeepSpeed 的 CPUAdam 编译失败。
开启ZERO-3 需要 CPUAdam，进行CPU offload，节省GPU显存。

hf download JunhaoZhuang/FlashVSR-v1.1

# 显存估算

policy + ref model：14GB（fp16）×2 =28GB