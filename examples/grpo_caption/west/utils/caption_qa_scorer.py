import json
import os
import re
import socket
import time
import urllib.error
import urllib.request


BAD_JSON_RETRY_FLAG = "__BAD_JSON_RETRY__"


class Qwen3VLLMText:
    def __init__(
        self,
        base_url=None,
        model_name=None,
        temperature=None,
        max_tokens=None,
        timeout=None,
        max_retries=None,
        retry_sleep=5.0,
    ):
        self.base_url = (base_url or os.getenv("CAPTION_QA_VLLM_BASE_URL", "http://127.0.0.1:8000/v1")).rstrip("/")
        self.model_name = model_name or os.getenv("CAPTION_QA_MODEL", "Qwen3-4B-Instruct-2507")
        self.temperature = float(
            temperature if temperature is not None else os.getenv("CAPTION_QA_TEMPERATURE", "0.0")
        )
        self.max_tokens = int(max_tokens if max_tokens is not None else os.getenv("CAPTION_QA_MAX_TOKENS", "256"))
        self.timeout = float(timeout if timeout is not None else os.getenv("CAPTION_QA_TIMEOUT", "300"))
        self.max_retries = int(
            max_retries if max_retries is not None else os.getenv("CAPTION_QA_MAX_RETRIES", "3")
        )
        self.retry_sleep = retry_sleep

    def infer(self, conversation, debug=False):
        messages = self._conversation_to_messages(conversation)
        if debug:
            print("==== QWEN3 VLLM MESSAGES ====")
            print(messages)

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        response = self._post_json(f"{self.base_url}/chat/completions", payload)
        choice = response.get("choices", [{}])[0]
        message = choice.get("message", {})
        return message.get("content", "").strip()

    def check_server(self):
        try:
            with urllib.request.urlopen(f"{self.base_url}/models", timeout=min(self.timeout, 10.0)) as response:
                body = response.read().decode("utf-8")
                payload = json.loads(body)
        except Exception as exc:
            raise RuntimeError(f"Qwen3 vLLM server is not healthy at {self.base_url}: {exc}") from exc

        model_ids = [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]
        if self.model_name not in model_ids:
            raise RuntimeError(
                f"Qwen3 vLLM server at {self.base_url} does not expose model "
                f"{self.model_name!r}. Available models: {model_ids}"
            )

    def _conversation_to_messages(self, conversation):
        messages = []
        for msg in conversation:
            messages.append(
                {
                    "role": msg.get("role", "user"),
                    "content": self._content_to_text(msg.get("content", "")),
                }
            )
        return messages

    def _content_to_text(self, content):
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(item.get("text", "") for item in content if item.get("type") == "text")
        return str(content)

    def _post_json(self, url, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = response.read().decode("utf-8")
                    return json.loads(body)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"vLLM request failed: HTTP {exc.code}: {body}")
            except (urllib.error.URLError, TimeoutError, socket.timeout, json.JSONDecodeError) as exc:
                last_error = exc

            print(f"[WARN] caption QA vLLM request failed ({attempt}/{self.max_retries}): {last_error}")
            if attempt < self.max_retries:
                time.sleep(self.retry_sleep)

        print(f"[ERROR] caption QA reward skips sample after {self.max_retries} failed retries: {last_error}")
        return {"choices": [{"message": {"content": ""}}]}


class CaptionOnlyPrompt:
    SYS_PROMPT = (
        "You are an expert in reasoning over audio captions.\n"
        "Answer the question ONLY using the given caption. "
        "Do NOT infer information not explicitly stated.\n\n"

        "If the caption is sufficient, output:\n"
        "{\"answer\": \"C\"}\n"
        "The answer field must contain ONLY one choice letter (A/B/C/D/E/F/..).\n\n"

        "If the caption lacks information, do NOT guess. Output:\n"
        "{\"reason\": \"This audio caption lacks key information about ... and is insufficient to infer the answer.\"}\n\n"

        "Output valid JSON only. "
        "No markdown or extra text outside JSON."
    )

    FEW_SHOT = (
        "Examples:\n\n"

        "Example 1: enough information\n"
        "Caption:\n"
        "A dog is barking loudly in the background.\n\n"
        "Question:\n"
        "What animal is making the sound?\n\n"
        "Choices:\n"
        "A. Cat\n"
        "B. Dog\n"
        "C. Bird\n"
        "D. Horse\n\n"
        "Output:\n"
        "{\"answer\": \"B\"}\n\n"

        "Example 2: not enough information\n"
        "Caption:\n"
        "Someone is speaking indoors.\n\n"
        "Question:\n"
        "Based on the given audio, identify the source of the speech.\n\n"
        "Choices:\n"
        "A. A child\n"
        "B. A woman\n"
        "C. An adult man\n"
        "D. A teenager\n\n"
        "Output:\n"
        "{\"reason\": \"This audio caption lacks key information about the speaker's age and gender, and is insufficient to infer the answer.\"}\n\n"
    )


    def build(self, question, choices, caption):
        choice_str = "\n".join(f"{chr(65 + i)}. {choice}" for i, choice in enumerate(choices))
        user_prompt = (
            f"{self.FEW_SHOT}\n\n"
            "Now answer the following question.\n\n"
            f"Caption:\n{caption}\n\n"
            f"Question:\n{question}\n\n"
            f"Choices:\n{choice_str}\n\n"
            "Output:"
        )
        return [
            {"role": "system", "content": [{"type": "text", "text": self.SYS_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
        ]


def extract_choice(pred, num_choices=4):
    if pred is None:
        return None

    pred = str(pred).strip()
    assistant_match = re.search(r"assistant\s*\n?(.*)$", pred, flags=re.IGNORECASE | re.DOTALL)
    if assistant_match:
        pred = assistant_match.group(1).strip()

    valid_choices = "".join(chr(65 + i) for i in range(num_choices))
    pattern = f"[{valid_choices}]"

    match = re.search(
        rf"(?:FINAL\s+ANSWER|ANSWER)\s*(?:IS|:)?\s*({pattern})\b",
        pred,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).upper()

    match = re.search(rf"^\s*({pattern})\s*[\.\:\)]", pred, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()

    match = re.fullmatch(rf"\s*({pattern})\s*", pred, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()

    return None


def extract_json_object(text):
    if text is None:
        return None

    text = str(text).strip()
    assistant_match = re.search(r"assistant\s*\n?(.*)$", text, flags=re.IGNORECASE | re.DOTALL)
    if assistant_match:
        text = assistant_match.group(1).strip()

    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    return None


def parse_caption_qa_output(pred, num_choices=4):
    obj = extract_json_object(pred)
    if obj is None:
        return {
            "status": "bad_json",
            "choice": BAD_JSON_RETRY_FLAG,
            "reason": None,
            "json_parse_ok": False,
            "raw_json": None,
        }

    if "answer" in obj:
        pred_choice = extract_choice(str(obj.get("answer", "")), num_choices=num_choices)
        if pred_choice is None:
            return {
                "status": "invalid_schema",
                "choice": None,
                "reason": None,
                "json_parse_ok": True,
                "raw_json": obj,
            }
        return {
            "status": "answer",
            "choice": pred_choice,
            "reason": None,
            "json_parse_ok": True,
            "raw_json": obj,
        }

    if "reason" in obj:
        return {
            "status": "abstain",
            "choice": None,
            "reason": str(obj.get("reason", "")),
            "json_parse_ok": True,
            "raw_json": obj,
        }

    return {
        "status": "invalid_schema",
        "choice": None,
        "reason": None,
        "json_parse_ok": True,
        "raw_json": obj,
    }


def choice_for_answer(answer, choices):
    if choices is None:
        return None
    try:
        idx = list(choices).index(answer)
        return chr(65 + idx)
    except ValueError:
        return extract_choice(answer, num_choices=len(choices))
