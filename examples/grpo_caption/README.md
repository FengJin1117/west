# 项目介绍

- 目的：提升模型的caption效果。

# TODO:

- oracle test：直接拿模型回答失败样例训练。
- 


# GRPO Caption 实现方案
方案一：QA accuracy  reward（参考工作：CapRL: image GRPO）
   - 数据集：Audio QA pairs。AVQA数据集（现成的）
Rollout：
audio
   ↓
🔥ALM captioner
   ↓
caption

reward计算：
    caption + question
       ↓
    ❄️text LLM （Qwen3-4B-Instruct-2507）
       ↓
    answer


```
bash run.sh --stage prepare > prepare.log 2>&1 &
```

# 具体训练

- prepare阶段：将 `metadata + audio_dir` 转换成HF形式。（这个过程很快，音频软链接到原始audio位置）
- train阶段：使用GRPO训练ALM Captioner。

# 评测指令

python3 run_caption_qa.py \
  --caption_file captions.jsonl \
  --out_file exp/caption_qa_mmsu.json \
  --benchmark mmsu \
  --base_url http://127.0.0.1:8001/v1 \
  --model_name Qwen3-4B-Instruct-2507