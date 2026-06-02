#!/usr/bin/env python3
"""Convert MMAU test-mini metadata and wav files to a local HF DatasetDict."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path

import soundfile as sf
from datasets import Dataset, DatasetDict, Features, Sequence, Value


DEFAULT_JSON = "/data2/fwh/west/examples/grpo/data/MMAU/mmau-test-mini.json"
DEFAULT_AUDIO_DIR = "/data2/fwh/datasets/test-mini-audios"
DEFAULT_OUTPUT_DIR = "data/mmau-test-mini-hf"


def _audio_path(audio_dir: Path, audio_id: str) -> Path:
    return audio_dir / Path(audio_id).name


def _category(item: dict) -> str:
    category = item.get("category", "")
    sub_category = item.get("sub-category", "")
    if isinstance(category, list):
        category = "/".join(str(x) for x in category)
    if sub_category:
        return f"{category} / {sub_category}"
    return str(category)


def _soundfile_readable(audio_path: Path) -> bool:
    try:
        sf.info(audio_path)
        return True
    except sf.LibsndfileError:
        return False


def _normalize_audio(audio_path: Path, normalized_audio_dir: Path | None) -> Path:
    if _soundfile_readable(audio_path):
        return audio_path
    if normalized_audio_dir is None:
        raise ValueError(
            f"{audio_path} cannot be decoded by soundfile; pass --normalized-audio-dir "
            "to convert non-WAV inputs without modifying the source files"
        )

    normalized_audio_dir.mkdir(parents=True, exist_ok=True)
    normalized_path = normalized_audio_dir / audio_path.name
    if not normalized_path.is_file():
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(audio_path), "-c:a", "pcm_s16le", str(normalized_path)],
            check=True,
        )
    if not _soundfile_readable(normalized_path):
        raise ValueError(f"Normalized audio is still unreadable: {normalized_path}")
    return normalized_path


def _build_rows(data: list[dict], audio_dir: Path, normalized_audio_dir: Path | None = None) -> list[dict]:
    rows = []
    for item in data:
        audio_path = _audio_path(audio_dir, item["audio_id"])
        if not audio_path.is_file():
            raise FileNotFoundError(f"Missing audio file for {item['id']}: {audio_path}")
        audio_path = _normalize_audio(audio_path, normalized_audio_dir)

        choices = item["choices"]
        answer = item["answer"]
        if answer not in choices:
            raise ValueError(f"Answer is not in choices for {item['id']}: {answer!r} vs {choices!r}")

        rows.append(
            {
                "audio": str(audio_path),
                "key": item["id"],
                "question": item["question"],
                "options": choices,
                "answer_index": choices.index(answer),
                "category": _category(item),
                "answer": answer,
                "audio_id": item["audio_id"],
                "dataset": item.get("dataset", ""),
                "task": item.get("task", ""),
                "difficulty": item.get("difficulty", ""),
                "sub_category": item.get("sub-category", ""),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", default=DEFAULT_JSON, help="Path to mmau-test-mini.json")
    parser.add_argument("--audio-dir", default=DEFAULT_AUDIO_DIR, help="Directory containing test-mini wav files")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output local HF dataset directory")
    parser.add_argument(
        "--normalized-audio-dir",
        default=None,
        help="Optional directory for soundfile-compatible WAV conversions of mislabeled inputs",
    )
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    parser.add_argument("--train-size", type=int, default=900, help="Number of training examples")
    parser.add_argument("--validation-size", type=int, default=None, help="Number of validation examples")
    parser.add_argument(
        "--validation-overlap",
        action="store_true",
        help="Sample validation examples from the training split instead of using the remaining rows",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace output directory if it exists")
    args = parser.parse_args()

    data_file = Path(args.data_file).resolve()
    audio_dir = Path(args.audio_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    normalized_audio_dir = Path(args.normalized_audio_dir).resolve() if args.normalized_audio_dir else None

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} already exists; pass --overwrite to replace it")
        shutil.rmtree(output_dir)

    with data_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise TypeError(f"Expected a list in {data_file}, got {type(data).__name__}")

    rows = _build_rows(data, audio_dir, normalized_audio_dir)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    if args.validation_overlap:
        validation_size = args.validation_size if args.validation_size is not None else len(rows) - args.train_size
        if args.train_size <= 0 or args.train_size > len(rows):
            raise ValueError(f"--train-size must be between 1 and {len(rows)}, got {args.train_size}")
        if validation_size <= 0 or validation_size > args.train_size:
            raise ValueError(f"--validation-size must be between 1 and {args.train_size}, got {validation_size}")
        train_rows = rows[: args.train_size]
        validation_rows = train_rows[:validation_size]
    else:
        if args.train_size <= 0 or args.train_size >= len(rows):
            raise ValueError(f"--train-size must be between 1 and {len(rows) - 1}, got {args.train_size}")
        train_rows = rows[: args.train_size]
        validation_rows = rows[args.train_size :]

    features = Features(
        {
            "audio": Value("string"),
            "key": Value("string"),
            "question": Value("string"),
            "options": Sequence(Value("string")),
            "answer_index": Value("int64"),
            "category": Value("string"),
            "answer": Value("string"),
            "audio_id": Value("string"),
            "dataset": Value("string"),
            "task": Value("string"),
            "difficulty": Value("string"),
            "sub_category": Value("string"),
        }
    )
    dataset = DatasetDict(
        {
            "train": Dataset.from_list(train_rows, features=features),
            "validation": Dataset.from_list(validation_rows, features=features),
        }
    )
    dataset.save_to_disk(str(output_dir))

    print(f"Wrote {output_dir}")
    print(
        f"train={len(train_rows)} validation={len(validation_rows)} "
        f"validation_overlap={args.validation_overlap} seed={args.seed}"
    )


if __name__ == "__main__":
    main()
