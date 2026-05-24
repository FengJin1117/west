# batch数目

官方vllm qwen2.5_omni分支没有限制batch数目，可以最多到并发数量64个。需要prompt保持同构。

来源@：vllm/examples/offline_inference/qwen2_5_omni/end2end.py

# MMSU 输出

原始报错：TypeError: argument 'ids': 'str' object cannot be interpreted as an integer

```json
{'prompt': ['<|im_start|>system\n'
            'You are a helpful assistant.<|im_end|>\n'
            '<|im_start|>user\n'
            "<|audio_bos|><|AUDIO|><|audio_eos|>What accent does the speaker's "
            'voice most likely correspond to? Please choose the answer from '
            "the following options: ['United States', 'Singapore', "
            "'Australia', 'Nigeria']. Output the final answer in <answer> "
            '</answer>.<|im_end|>\n'
            '<|im_start|>assistant\n'],

 'multi_modal_data': {'audio': [(array([ 2.9427635e-17,  2.5770039e-18, -1.8553596e-16, ...,
        0.0000000e+00,  0.0000000e+00,  0.0000000e+00], dtype=float32),
                                 16000)]}
}
```                                 