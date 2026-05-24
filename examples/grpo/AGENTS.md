# Project
本目录是 `west` 仓库里的 GRPO 音频问答训练示例。
目标是用 Qwen2-Audio / Qwen2.5-Omni 在 AVQA 数据上做 GRPO 训练，并用 MMAU、MMSU 做音频理解评测。
主要代码入口在仓库根目录的 `west/` 包，当前目录提供训练/评测脚本、DeepSpeed 配置、依赖和数据准备脚本。
后续修改优先围绕训练参数、prompt 模板、数据字段、奖励函数、vLLM 解码参数和 DeepSpeed 显存策略。

# 默认conda环境

- 训练环境：conda activate grpo
- 评测环境：conda activate vllm （跑推理的时候，比如评测MMSU，必须用`vllm`这个环境）

训练请开启tmux，不要使用默认的bash终端。

# Hot Files
`run.sh`
作用：主入口脚本；自动链接 `west`、`tools`，设置 `PYTHONPATH`、编译器、GPU 数，按 `stage` 执行 prepare/train/mmau/mmsu。
常改内容：`stage`、`run_name`、`prompt_template`、`save_steps`、`deepspeed_config`、`MODEL_NAME_OR_PATH`、数据路径、`iters`、`batch_size`、`master_port`、生成温度/长度/数量。

`eval_hf_origin.sh`
作用：评测原始 HF 模型的便捷脚本，复用 `decode_mmau.py` 和 `decode_mmsu.py`，输出到 `exp/hf_origin_qwen2_5_omni_7b`。
常改内容：`CUDA_VISIBLE_DEVICES`、`stage`、`model_name_or_path`、`prompt_template`、`batch_size`、输出目录和日志重定向。

`conf/ds_zero3_omni.json`
作用：当前 `run.sh` 默认 DeepSpeed 配置；ZeRO-3，optimizer/param CPU offload，针对 Omni 额外设置小 bucket 和 `memory_efficient_linear=false`。
常改内容：ZeRO stage、CPU offload、`reduce_bucket_size`、`stage3_prefetch_bucket_size`、`stage3_param_persistence_threshold`、batch/accumulation auto 值、`steps_per_print`。

`conf/ds_zero3.json`
作用：通用 ZeRO-3 配置，bucket 多为 auto，适合和 HF Trainer 自动参数联动。
常改内容：offload 策略、bucket auto/固定值、保存时是否 gather 16bit 权重。

`conf/ds_zero1.json`
作用：轻量 ZeRO-1 配置，不做参数切分，适合显存充足或定位 ZeRO-3 问题时对照。
常改内容：stage、bucket 大小、是否 overlap/reduce_scatter、batch/accumulation auto 值。

`../../west/bin/train_grpo.py`
作用：训练 Python 入口；定义 `CustomTrainingArguments`，加载模型/processor/dataset，选择 prompt template 和 reward funcs，然后构造 `GRPOTrainer`。
常改内容：默认学习率、batch、梯度累积、epoch/max_steps、`max_prompt_length`、`max_completion_length`、`num_generations`、`temperature`、`beta`、`template`、`reward_weights`、模型类型分支。

`../../west/trainer/grpo_trainer.py`
作用：GRPO 核心实现；rollout 生成、logprob、reward、advantage、KL、loss、metrics 都在这里。
常改内容：`GenerationConfig`、`return_audio`、logprob 输入字段、reward 加权、advantage 标准化、KL 公式/系数、loss mask、`_metrics` 日志项。

`../../west/dataset/hf_dataset.py`
作用：HF 音频数据集适配；自动区分 AVQA/MMSU，重采样到 16k，组装 chat prompt、audio、solution、meta_data，并提供 trainer collate。
常改内容：AVQA/MMSU 字段映射、选项解析、`video` 到 `audio` 文本替换、音频裁剪、`max_prompt_length` 截断、`meta_data` 结构。

`../../west/utils/rewards.py`
作用：奖励函数；当前包含答案精确匹配、`<answer>` 格式、`<think>` 格式奖励。
常改内容：答案抽取正则、大小写/空白/选项字母归一化、部分匹配、多奖励权重配合 `train_grpo.py`。

`../../west/utils/constants.py`
作用：prompt 模板注册表；`default`、`think`、`new`、`caption` 都从这里进入训练和评测。
常改内容：模板文本、是否要求 `<answer>`/`<think>` 标签、新增模板时同步 `TEMPLATE_MAP` 和入口参数 choices。

`../../west/bin/decode_mmau.py`
作用：MMAU vLLM 解码入口；读取 JSON 和 wav，构造音频 prompt，生成后抽取 answer/think 并保存结果。
常改内容：`batch_size`、`tensor_parallel_size`、`max_new_tokens`、`temperature`、`max_audio_duration_in_seconds`、`max_model_len`、输出字段、answer/think 抽取。

`../../west/bin/decode_mmsu.py`
作用：MMSU vLLM 解码入口；复用 `HFAudioDataset`，生成结果并计算总准确率和层级 category 准确率。
常改内容：`split`、`num_samples`、`batch_size`、`max_model_len`、音频输入格式、正确性判断、category 解析和输出 JSON 结构。

`scripts/download_mmau_test.sh`
作用：prepare 阶段下载/解压 MMAU mini 音频；会 clone MMAU 并从 Google Drive 拉 `test-mini-audios.tar.gz`。
常改内容：MMAU 仓库地址、Google Drive `FILEID`、是否保留压缩包、非交互运行时的 `read` 行为。

`requirements.txt` / `environment.yaml`
作用：环境依赖；`requirements.txt` 是轻量 pip 依赖，`environment.yaml` 固定 conda/Python/GCC/CUDA/Torch/vLLM 相关版本。
常改内容：`torch`/`torchaudio`/`transformers`/`deepspeed`/`trl`/`vllm`/`flash-attn` 版本，GCC 版本需和 DeepSpeed 编译兼容。

# Workflow
优先从 git 热点入手：本示例历史高频文件是 `run.sh`、`conf/ds_zero*.json`、`requirements.txt`、`scripts/download_mmau_test.sh`；当前工作区还常动 `west/bin/train_grpo.py`、`west/trainer/grpo_trainer.py`、两个 decode 脚本。
不要读取 `.log` 日志；排查运行问题时看入口脚本、输出目录命名和 Python logging/print 位置即可。
训练入口：`CUDA_VISIBLE_DEVICES=0,1 stage=train bash run.sh --run-name NAME --prompt-template default`，脚本参数通过 `tools/parse_options.sh` 覆盖同名 shell 变量。
准备入口：`stage=prepare bash run.sh`，会下载 MMSU、AVQA、Qwen2.5-Omni 和 MMAU mini 数据。
MMAU 评测入口：`stage=mmau bash run.sh --run-name NAME --prompt-template default`；checkpoint 轮次在 `run.sh` 的 `iters=(...)`。
MMSU 评测入口：`stage=mmsu bash run.sh --run-name NAME --prompt-template default`；原始模型 baseline 用 `eval_hf_origin.sh`。
调训练 loss/显存：先看 `train_grpo.py` 参数默认值和 `run.sh` 传参，再看 `grpo_trainer.py` 的 `_rollout`、`_compute_logprobs`、`compute_loss`，最后切换 `ds_zero3_omni.json`/`ds_zero1.json` 做对照。
调数据字段：先看 `HFAudioDataset.__getitem__` 的 AVQA/MMSU 分支，再看 `collate_fn` 里的 `meta_data`；reward 只从 `meta_data[0]` 的 solutions 取标签。
调 prompt：改 `constants.py` 后确认 `train_grpo.py`、`decode_mmau.py`、`decode_mmsu.py` 的 `choices` 是否允许该模板。
调评测正确率：MMAU 依赖外部 `data/MMAU/evaluation.py`；MMSU 在 `decode_mmsu.py` 内用 `model_answer == item["solution"]` 精确匹配。
Omni 模型加载在 `train_grpo.py` 中使用 `Qwen2_5OmniForConditionalGeneration.from_pretrained(..., enable_audio_output=False)`；vLLM 解码限制 `limit_mm_per_prompt={"audio": 1, "image": 0, "video": 0}` 以避免走视觉通路。
DeepSpeed CPU Adam 需要合适 GCC；`run.sh` 会设置 `CC=$CONDA_PREFIX/bin/gcc` 和 `CXX=$CONDA_PREFIX/bin/g++`。
输出默认在 `exp/${run_name}`；checkpoint 目录形如 `checkpoint-1000`，评测结果目录由 checkpoint、benchmark、template 共同组成。
