# 关键文件

- qwen3 llm封装：west/utils/caption_qa_scorer.py

## Qwen2.5-Omni-7B

- Caption prompt: west/utils/constants.py
- 

## Qwen3-4B vllm

- QA prompt：west/utils/caption_qa_scorer.py:100-155
- vLLM请求封装：west/utils/caption_qa_scorer.py:13-51

## 启动脚本

- 训练启动脚本：start_train.sh
- vLLM 服务脚本：start_vllm.sh


# 评测过程

先跑captiopn，后QA。