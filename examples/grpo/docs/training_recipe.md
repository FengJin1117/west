# 这里的Training Recipe做了什么？

训练数据：AVQA，MMSU

# 训练参数设置

- num_generations：一条样本生成多少个答案，默认为4
- temporature：比较稳妥、保守的设置，默认0.7。t太低，多样性不够，这样采样多次意义不大；t太高，生成的答案质量不稳定，可能会有很多垃圾答案。
- hf_dataset_path：默认选avqa_hf_dataset_path。