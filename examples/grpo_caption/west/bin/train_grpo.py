"""GRPO training script for Qwen2-Audio models.

This script implements Group Relative Policy Optimization (GRPO) training
for audio question answering tasks using Qwen2-Audio models.
"""

'''
    这里的注释及时更新，现在还可以支持Qwen2.5-Omni模型。
'''

import logging
from dataclasses import dataclass, field
from typing import Optional

from transformers import (AutoProcessor, HfArgumentParser,
                          Qwen2_5OmniForConditionalGeneration,
                          Qwen2AudioForConditionalGeneration,
                          TrainingArguments)

from west.dataset.hf_dataset import HFAudioDataset
from west.trainer.grpo_trainer import GRPOTrainer
from west.utils.constants import TEMPLATE_MAP
from west.utils.rewards import (accuracy_reward, caption_qa_accuracy_reward,
                                format_reward,
                                format_reward_answer, format_reward_think)


# Define custom training arguments for GRPO（CLI）
# 什么是dataclass？它是Python 3.7引入的一种装饰器，用于简化类的定义。使用@dataclass装饰器可以自动生成一些常用的方法，如__init__、__repr__、__eq__等，使得代码更加简洁和易读。在这里，我们定义了一个CustomTrainingArguments类，继承自TrainingArguments，并添加了一些特定于GRPO训练的参数。

'''
    这里的参数包括以下几类：
1. 基础参数：learning_rate、deepspeed、model_name_or_path、output_dir、hf_dataset_path、use_wandb、remove_unused_columns
2. 训练参数：per_device_train_batch_size、gradient_accumulation_steps、num_train_epochs、max_steps
3. 生成参数：max_prompt_length、max_completion_length、num_generations、temperature
4. 奖励参数：beta
5. 模板参数：template
6. 日志和保存参数：logging_steps、save_steps、save_only_model、report_to、run_name
7. 其他参数：seed、data_seed、bf16
'''

@dataclass
class CustomTrainingArguments(TrainingArguments):
    """Arguments for GRPO training."""
    learning_rate: float = field(
        default=1e-6,
        metadata={"help": "Learning rate"},
    )
    deepspeed: Optional[str] = field(
        default=None,
        metadata={"help": "DeepSpeed config path"},
    )
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Model name or path"},
    )
    output_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Output directory for model"},
    )
    hf_dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to HuggingFace dataset"},
    )
    use_wandb: Optional[str] = field(
        default="false",
        metadata={"help": "Whether to use wandb for logging"},
    )
    remove_unused_columns: Optional[bool] = field(
        default=False,
        metadata={"help": "Set to False to keep all columns"},
    )

    # Training
    per_device_train_batch_size: int = field(
        default=1,
        metadata={"help": "Batch size per device for training"},
    )
    # 每2个batch更新一次模型参数。
    # 连续计算 2 个 mini-batch 的梯度，不立刻更新模型参数，而是把梯度累积起来，等到第 2 个 batch 结束后再执行一次 optimizer.step()。
    # steps = 数据量 / (batch_size * gradient_accumulation_steps)，因此可
    # 更多是节省显存，在显存有限的情况下，模拟更大的batch size。
    gradient_accumulation_steps: int = field(
        default=2,
        metadata={"help": "Number of gradient accumulation steps"},
    )
    num_train_epochs: int = field(
        default=2,
        metadata={"help": "Number of training epochs"},
    )
    max_steps: int = field(
        default=1000,
        metadata={"help": "Maximum number of training steps"},
    )

    # Generation
    max_prompt_length: int = field(
        default=1024,
        metadata={"help": "Maximum prompt length for generation"},
    )
    max_completion_length: int = field(
        default=1024,
        metadata={"help": "Maximum completion length for generation"},
    )
    num_generations: int = field(
        default=8,
        metadata={"help": "Number of generations per prompt"},
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "Sampling temperature"},
    )

    beta: float = field(
        default=0.04,
        metadata={"help": "KL penalty coefficient"},
    )

    # Template
    template: str = field(
        default="default",
        metadata={"help": "Prompt template type: default, think, new, caption"},
    )

    # Logging & Saving
    logging_steps: int = field(
        default=1,
        metadata={"help": "Log every N steps"},
    )
    save_steps: int = field(
        default=100,
        metadata={"help": "Save every N steps"},
    )
    save_only_model: bool = field(
        default=True,
        metadata={"help": "Save only model weights"},
    )
    report_to: list[str] = field(
        default_factory=list,
        metadata={"help": "Reporting integrations"},
    )
    run_name: str = field(
        default="AQA-GRPO",
        metadata={"help": "Run name for logging"},
    )

    # Misc
    seed: int = field(
        default=42,
        metadata={"help": "Random seed"},
    )
    data_seed: int = field(
        default=42,
        metadata={"help": "Data shuffling seed"},
    )
    bf16: bool = field(
        default=True,
        metadata={"help": "Use bfloat16 precision"},
    )


def main():
    parser = HfArgumentParser(CustomTrainingArguments)
    args = parser.parse_args_into_dataclasses()[0]

    if not args.report_to:
        args.report_to = ["wandb"] if args.use_wandb == "true" else []

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.disable(logging.WARNING)
    logging.info(f"Training arguments: {args}")

    logging.info(f"Loading model from: {args.model_name_or_path}")
    if "Qwen2-Audio-7B-Instruct" in args.model_name_or_path:
        model = Qwen2AudioForConditionalGeneration.from_pretrained(args.model_name_or_path)
        ref_model = Qwen2AudioForConditionalGeneration.from_pretrained(args.model_name_or_path)
    elif "Qwen2.5-Omni" in args.model_name_or_path:
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            args.model_name_or_path,
            enable_audio_output=False,
        )
        ref_model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            args.model_name_or_path,
            enable_audio_output=False,
        )
    else:
        raise ValueError(f"Model {args.model_name_or_path} not supported")
    processor = AutoProcessor.from_pretrained(args.model_name_or_path)

    logging.info(f"Loading dataset from: {args.hf_dataset_path}")
    prompt_template = TEMPLATE_MAP[args.template]
    logging.info(f"Using template: {args.template}")
    train_dataset = HFAudioDataset(
        args.hf_dataset_path,
        processor=processor,
        split="train",
        max_prompt_length=args.max_prompt_length,
        prompt_template=prompt_template,
    )
    eval_dataset = HFAudioDataset(
        args.hf_dataset_path,
        processor=processor,
        split="validation",
        max_prompt_length=args.max_prompt_length,
        prompt_template=prompt_template,
    )

    if args.template == "default":
        reward_funcs = [accuracy_reward, format_reward]
        reward_weights = None  # Use equal weights
    elif args.template == "think":
        reward_funcs = [accuracy_reward, format_reward_answer, format_reward_think]
        reward_weights = [0.8, 0.1, 0.1]
    elif args.template == "caption":
        reward_funcs = [caption_qa_accuracy_reward]
        reward_weights = [1.0]
    else:
        raise ValueError(f"Template {args.template} not supported")

    '''
        GRPO训练的显存占用组成：
        1. 训练模型(大头)
            - 除权重外，还有梯度、激活值
        2. ref模型
        3. rollout生成的样本（KV-Cache）
        4. optimizer状态（如果使用Deepspeed Zero2/3，会offload到CPU，因此就没有这部分）
    '''

    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        processor=processor,
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=train_dataset.collate_fn,
        reward_weights=reward_weights,
    )

    trainer.train()


if __name__ == "__main__":
    main()
