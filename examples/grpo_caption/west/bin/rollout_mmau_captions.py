"""Roll out multiple MMAU captions with Qwen2.5-Omni and score them with Qwen3."""

import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402

from tqdm import tqdm  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from west.bin.decode_mmau import _get_audio, _get_prompt  # noqa: E402
from west.utils.caption_qa_scorer import (  # noqa: E402
    CaptionOnlyPrompt,
    Qwen3VLLMText,
    choice_for_answer,
    parse_caption_qa_output,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Roll out MMAU audio captions and score them with Qwen3")
    parser.add_argument("--model_path", required=True, help="Qwen2.5-Omni model directory")
    parser.add_argument("--data_file", required=True, help="MMAU JSON file")
    parser.add_argument("--audio_dir", required=True, help="MMAU audio root directory")
    parser.add_argument("--out_file", required=True, help="Caption rollout output JSON")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file")
    parser.add_argument("--batch_size", type=int, default=1, help="Omni input batch size")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--num_generations", type=int, default=16, help="Captions sampled for each audio")
    parser.add_argument("--temperature", type=float, default=0.7, help="Omni caption sampling temperature")
    parser.add_argument("--top_p", type=float, default=1.0, help="Omni caption nucleus sampling threshold")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Maximum tokens per caption")
    parser.add_argument("--max_model_len", type=int, default=8000)
    parser.add_argument("--max_audio_duration_in_seconds", type=int, default=30)
    parser.add_argument("--num_samples", type=int, default=None, help="Only process the first N MMAU samples")
    parser.add_argument("--qa_workers", type=int, default=32, help="Concurrent Qwen3 requests")
    parser.add_argument("--caption_qa_base_url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--caption_qa_model", default="Qwen3-4B-Instruct-2507")
    parser.add_argument("--caption_qa_temperature", type=float, default=0.0)
    parser.add_argument("--caption_qa_max_tokens", type=int, default=256)
    return parser.parse_args()


def _choice_to_answer_text(choice, choices):
    if choice is None:
        return ""
    index = ord(choice) - ord("A")
    return choices[index] if 0 <= index < len(choices) else ""


def _score_caption(example, caption, qa_model, qa_prompt):
    conversation = qa_prompt.build(
        question=example["question"],
        choices=example["choices"],
        caption=caption,
    )
    response = qa_model.infer(conversation)
    parsed = parse_caption_qa_output(response, num_choices=len(example["choices"]))
    model_choice = parsed["choice"] if parsed["status"] == "answer" else None
    ground_truth_choice = choice_for_answer(example["answer"], example["choices"])
    return {
        "caption": caption,
        "model_output": _choice_to_answer_text(model_choice, example["choices"]),
        "model_answer_choice": model_choice,
        "ground_truth_choice": ground_truth_choice,
        "caption_qa_response": response,
        "caption_qa_parsed": parsed,
        "is_correct": ground_truth_choice is not None and model_choice == ground_truth_choice,
    }


def _build_metrics(results):
    qa_results = [qa for item in results for qa in item["caption_qa_rollout"]]
    correct = sum(qa["is_correct"] for qa in qa_results)
    answered = sum(qa["caption_qa_parsed"]["status"] == "answer" for qa in qa_results)
    oracle_correct = sum(any(qa["is_correct"] for qa in item["caption_qa_rollout"]) for item in results)
    total = len(qa_results)
    return {
        "num_samples": len(results),
        "num_generations": len(results[0]["caption_rollout"]) if results else 0,
        "total_caption_qa_pairs": total,
        "answered_caption_qa_pairs": answered,
        "correct_caption_qa_pairs": correct,
        "caption_qa_accuracy": correct / total if total else 0.0,
        "caption_qa_answer_rate": answered / total if total else 0.0,
        "oracle_correct_samples": oracle_correct,
        "oracle_accuracy_at_n": oracle_correct / len(results) if results else 0.0,
    }


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.info(args)

    if not args.force and os.path.exists(args.out_file) and os.path.getsize(args.out_file) > 0:
        raise FileExistsError(f"{args.out_file} already exists; pass --force to overwrite it")

    out_dir = os.path.abspath(os.path.dirname(args.out_file))
    os.makedirs(out_dir, exist_ok=True)

    qa_model = Qwen3VLLMText(
        base_url=args.caption_qa_base_url,
        model_name=args.caption_qa_model,
        temperature=args.caption_qa_temperature,
        max_tokens=args.caption_qa_max_tokens,
    )
    qa_model.check_server()
    qa_prompt = CaptionOnlyPrompt()

    llm = LLM(
        model=args.model_path,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size * args.num_generations,
        limit_mm_per_prompt={"audio": 1, "image": 0, "video": 0},
        tensor_parallel_size=args.tensor_parallel_size,
    )
    processor = AutoProcessor.from_pretrained(args.model_path)
    sampling_params = SamplingParams(
        n=args.num_generations,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
    )

    with open(args.data_file, encoding="utf-8") as f:
        data = json.load(f)
    if args.num_samples is not None:
        data = data[:args.num_samples]

    results = [None] * len(data)
    future_positions = {}
    with ThreadPoolExecutor(max_workers=args.qa_workers) as executor:
        for start in tqdm(range(0, len(data), args.batch_size), desc="Omni caption rollout"):
            batch = data[start:start + args.batch_size]
            batch_inputs = []
            for example in batch:
                audio_path = os.path.join(args.audio_dir, example["audio_id"])
                batch_inputs.append(
                    {
                        "prompt": _get_prompt(example, processor, template="caption"),
                        "multi_modal_data": {
                            "audio": [_get_audio(audio_path, args.max_audio_duration_in_seconds)]
                        },
                    }
                )

            outputs = llm.generate(batch_inputs, sampling_params=sampling_params)
            for offset, (example, output) in enumerate(zip(batch, outputs)):
                result_index = start + offset
                captions = [candidate.text.strip() for candidate in output.outputs]
                results[result_index] = {
                    **example,
                    "caption_rollout": captions,
                    "caption_qa_rollout": [None] * len(captions),
                }
                for caption_index, caption in enumerate(captions):
                    future = executor.submit(_score_caption, example, caption, qa_model, qa_prompt)
                    future_positions[future] = (result_index, caption_index)

        for future in tqdm(as_completed(future_positions), total=len(future_positions), desc="Qwen3 caption QA"):
            result_index, caption_index = future_positions[future]
            results[result_index]["caption_qa_rollout"][caption_index] = future.result()

    for result in results:
        qa_rollout = result["caption_qa_rollout"]
        correct = sum(qa["is_correct"] for qa in qa_rollout)
        result["caption_qa_correct_count"] = correct
        result["caption_qa_accuracy"] = correct / len(qa_rollout) if qa_rollout else 0.0

    with open(args.out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    metrics = _build_metrics(results)
    metrics_file = f"{args.out_file}.metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    logging.info("Results saved to %s", args.out_file)
    logging.info("Metrics saved to %s", metrics_file)
    logging.info("Caption QA accuracy: %.2f%%", metrics["caption_qa_accuracy"] * 100)
    logging.info("Oracle accuracy@%d: %.2f%%", metrics["num_generations"], metrics["oracle_accuracy_at_n"] * 100)


if __name__ == "__main__":
    main()
