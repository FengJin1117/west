import re

from west.utils.caption_qa_scorer import (CaptionOnlyPrompt, Qwen3VLLMText,
                                          choice_for_answer,
                                          parse_caption_qa_output)


_CAPTION_QA_MODEL = None
_CAPTION_QA_PROMPT = CaptionOnlyPrompt()


def _get_caption_qa_model():
    global _CAPTION_QA_MODEL
    if _CAPTION_QA_MODEL is None:
        _CAPTION_QA_MODEL = Qwen3VLLMText()
    return _CAPTION_QA_MODEL


def accuracy_reward(hypos_list, ground_truth_list, **kwargs):
    """Reward function that checks if the completion is correct using exact string matching.

    Args:
        completions: List of completion dicts, each containing {"role": "assistant", "content": ...}
        solution: List of ground truth strings (may contain <answer> tags)
        **kwargs: Additional arguments (ignored)

    Returns:
        List of float rewards (1.0 for correct, 0.0 for incorrect)
    """
    rewards = []

    for prediction, ground_truth in zip(hypos_list, ground_truth_list):
        reward = 0.0
        try:
            # Extract answer from prediction if it has <answer> tags
            pred_match = re.search(r"<answer>(.*?)</answer>", prediction)
            pred_answer = pred_match.group(1).strip() if pred_match else prediction.strip()

            if pred_answer == ground_truth:
                reward = 1.0
        except Exception:
            print(f"Error extracting answer from prediction: {prediction}")
            print(f"Error extracting answer from ground truth: {ground_truth}")

        rewards.append(reward)

    return rewards


def format_reward(hypos_list, **kwargs):
    """Reward function that checks if the completion has a specific format.

    Args:
        completions: List of completion dicts, each containing {"role": "assistant", "content": ...}
        **kwargs: Additional arguments (ignored)

    Returns:
        List of float rewards (1.0 if format matches, 0.0 otherwise)
    """
    pattern = r"<answer>.*?</answer>"
    completion_contents = [hypo for hypo in hypos_list]
    matches = [re.fullmatch(pattern, content, re.DOTALL) for content in completion_contents]
    return [1.0 if match else 0.0 for match in matches]


def format_reward_answer(hypos_list, **kwargs):
    pattern = r"<answer>.*?</answer>"
    completion_contents = [hypo for hypo in hypos_list]
    matches = [re.findall(pattern, content, re.DOTALL) for content in completion_contents]
    return [1.0 if len(match) == 1 else 0.0 for match in matches]


def format_reward_think(hypos_list, **kwargs):
    pattern = r"<think>.*?</think>"
    completion_contents = [hypo for hypo in hypos_list]
    matches = [re.findall(pattern, content, re.DOTALL) for content in completion_contents]
    return [1.0 if len(match) == 1 else 0.0 for match in matches]


def caption_qa_accuracy_reward(hypos_list, ground_truth_list, questions=None, choices=None, **kwargs):
    rewards = []
    model = _get_caption_qa_model()

    if questions is None or choices is None:
        return [0.0 for _ in hypos_list]

    for caption, ground_truth, question, sample_choices in zip(
        hypos_list, ground_truth_list, questions, choices
    ):
        reward = 0.0
        try:
            gt_choice = choice_for_answer(ground_truth, sample_choices)
            if gt_choice is None:
                rewards.append(0.0)
                continue

            conversation = _CAPTION_QA_PROMPT.build(
                question=question,
                choices=sample_choices,
                caption=caption,
            )
            pred_text = model.infer(conversation, debug=False)
            parsed = parse_caption_qa_output(pred_text, num_choices=len(sample_choices))
            if parsed["status"] == "answer" and parsed["choice"] == gt_choice:
                reward = 1.0
        except Exception as exc:
            print(f"[WARN] caption QA reward failed: {exc}")

        rewards.append(reward)

    return rewards


if __name__ == "__main__":
    # Test accuracy_reward
    mock_hypos_list = [
        "<think>The cat is on the tree</think> <answer>D. on the tree</answer> "
        "<think>The cat is on the tree</think>"
    ]
    mock_ground_truth_list = ["D. on the tree"]

    print("Testing accuracy_reward:")
    print(f"  Prediction: {mock_hypos_list[0]}")
    print(f"  Solution:   {mock_ground_truth_list[0]}")
    print(f"  Reward:     {accuracy_reward(mock_hypos_list, mock_ground_truth_list)[0]}")

    # Test format_reward
    print("\nTesting format_reward:")
    print(f"  Content: {mock_hypos_list[0]}")
    print(f"  Reward:  {format_reward(mock_hypos_list)[0]}")

    # Test format_reward_answer and format_reward_think
    print("\nTesting format_reward_answer and format_reward_think:")
    print(f"  Content: {mock_hypos_list[0]}")
    print(f"  Reward:  {format_reward_answer(mock_hypos_list)[0]}")
    print(f"  Reward:  {format_reward_think(mock_hypos_list)[0]}")
