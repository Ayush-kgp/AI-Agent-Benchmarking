"""
Dataset loader for SQuAD benchmark.
Loads SQuAD v1.1, samples N examples, and prepares context chunks.
"""

import json
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from pathlib import Path

from datasets import load_dataset


@dataclass
class QASample:
    id: str
    question: str
    context: str
    answers: List[str]
    title: str = ""


@dataclass
class DatasetStats:
    total: int
    avg_question_len: float
    avg_context_len: float
    avg_answers: float


def load_squad_samples(
    num_samples: int = 1000,
    seed: int = 42,
    split: str = "validation",
) -> List[QASample]:
    """
    Load SQuAD v1.1 and return a reproducible sample of QASample objects.
    We use the validation split so ground-truth answers are available.
    """
    print(f"[Dataset] Loading SQuAD {split} split...")
    ds = load_dataset("rajpurkar/squad", split=split, trust_remote_code=True)

    random.seed(seed)
    indices = random.sample(range(len(ds)), min(num_samples, len(ds)))
    samples = []
    for i in indices:
        row = ds[i]
        answers = row["answers"]["text"]
        if not answers:
            continue
        samples.append(
            QASample(
                id=row["id"],
                question=row["question"],
                context=row["context"],
                answers=answers,
                title=row["title"],
            )
        )

    print(f"[Dataset] Loaded {len(samples)} samples from SQuAD.")
    return samples


def get_stats(samples: List[QASample]) -> DatasetStats:
    return DatasetStats(
        total=len(samples),
        avg_question_len=sum(len(s.question.split()) for s in samples) / len(samples),
        avg_context_len=sum(len(s.context.split()) for s in samples) / len(samples),
        avg_answers=sum(len(s.answers) for s in samples) / len(samples),
    )


def save_samples(samples: List[QASample], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = [
        {
            "id": s.id,
            "question": s.question,
            "context": s.context,
            "answers": s.answers,
            "title": s.title,
        }
        for s in samples
    ]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[Dataset] Saved {len(data)} samples → {path}")


def load_samples_from_file(path: str) -> List[QASample]:
    with open(path) as f:
        data = json.load(f)
    return [QASample(**d) for d in data]


if __name__ == "__main__":
    samples = load_squad_samples(num_samples=1000)
    stats = get_stats(samples)
    print(f"Stats: {stats}")
    save_samples(samples, "data/squad_1000.json")
