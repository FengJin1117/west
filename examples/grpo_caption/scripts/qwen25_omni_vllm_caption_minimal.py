#!/usr/bin/env python3
"""Minimal Qwen2.5-Omni audio-caption inference with vLLM.

Example:
    CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n vllm \
        python3 scripts/qwen25_omni_vllm_caption_minimal.py
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import torchaudio  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402


CAPTION_PROMPT = "Listen to the provided audio and produce a very detailed audio caption."


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-7B")
    parser.add_argument("--data-file", default="data/MMAU/mmau-test-mini.json")
    parser.add_argument("--audio-dir", default="data/MMAU")
    parser.add_argument("--output", default="exp/qwen25_omni_vllm_caption_minimal_10.json")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Keep at 1: the current Qwen2.5-Omni vLLM audio encoder only supports one audio prompt per batch",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=8000)
    parser.add_argument("--max-audio-seconds", type=int, default=30)
    return parser.parse_args()


def load_audio(path, max_audio_seconds, target_sample_rate=16000):
    waveform, sample_rate = torchaudio.load(path)
    if sample_rate != target_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)
    audio = waveform[0, : max_audio_seconds * target_sample_rate].numpy()
    return audio, target_sample_rate


def build_prompt(processor, audio_id):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": audio_id},
                {"type": "text", "text": CAPTION_PROMPT},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt[0] if isinstance(prompt, list) else prompt


def main():
    args = parse_args()
    if args.batch_size != 1:
        raise ValueError("Qwen2.5-Omni vLLM audio inference currently requires --batch-size 1")
    with open(args.data_file, encoding="utf-8") as f:
        samples = json.load(f)[: args.num_samples]
    if not samples:
        raise ValueError("No samples selected")

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
        limit_mm_per_prompt={"audio": 1, "image": 0, "video": 0},
    )
    processor = AutoProcessor.from_pretrained(args.model)
    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    results = []
    generation_seconds = 0.0
    for start in range(0, len(samples), args.batch_size):
        batch = samples[start : start + args.batch_size]
        inputs = []
        for sample in batch:
            audio_path = Path(args.audio_dir) / sample["audio_id"]
            inputs.append(
                {
                    "prompt": build_prompt(processor, sample["audio_id"]),
                    "multi_modal_data": {
                        "audio": [load_audio(audio_path, args.max_audio_seconds)],
                    },
                }
            )

        started_at = time.perf_counter()
        outputs = llm.generate(inputs, sampling_params=sampling_params)
        batch_seconds = time.perf_counter() - started_at
        generation_seconds += batch_seconds

        for sample, output in zip(batch, outputs):
            caption = output.outputs[0].text.strip()
            results.append({"id": sample["id"], "audio_id": sample["audio_id"], "caption": caption})
            print(f'[{len(results):02d}/{len(samples):02d}] {sample["id"]}: {caption}')

    metrics = {
        "num_samples": len(results),
        "batch_size": args.batch_size,
        "generation_seconds": generation_seconds,
        "average_generation_seconds_per_audio": generation_seconds / len(results),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"metrics": metrics, "results": results}, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
