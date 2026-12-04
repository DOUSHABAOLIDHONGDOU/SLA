"""Evaluation metrics for VQA and Multiple-Choice benchmarks."""

from __future__ import annotations

import re
from typing import Iterable, Sequence

VQA_SCORERS: tuple[str, ...] = ("paper", "exact")


def normalize_answer(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    for prefix in ("the answer is ", "answer is ", "answer "):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    return text


def extract_choice(text: str) -> str:
    text = text.strip().upper()
    if not text:
        return ""
    if text[0] in "ABCDE":
        return text[0]
    match = re.search(r"\b([ABCDE])\b", text)
    return match.group(1) if match else text[:1]


def exact_vqa_score(prediction: str, answers: Iterable[str]) -> float:
    """Strict normalized exact-match VQA consensus score."""
    pred = normalize_answer(prediction)
    gt = [normalize_answer(a) for a in answers if str(a).strip()]
    if not pred or not gt:
        return 0.0
    exact_count = sum(pred == answer for answer in gt)
    if len(gt) == 1:
        return float(exact_count == 1)
    return min(1.0, exact_count / 3.0)


def paper_vqa_score(prediction: str, answers: Iterable[str]) -> float:
    """Short-phrase VQA scorer matching Paper Table 1 evaluation."""
    pred = normalize_answer(prediction)
    gt = [normalize_answer(a) for a in answers if str(a).strip()]
    if not pred or not gt:
        return 0.0
    if len(gt) == 1:
        answer = gt[0]
        return 1.0 if pred == answer or (answer and (answer in pred or pred in answer)) else 0.0
    exact_count = sum(pred == answer for answer in gt)
    if exact_count:
        return min(1.0, exact_count / 3.0)
    return 1.0 if any(answer and (answer in pred or pred in answer) for answer in gt) else 0.0


def vqa_score(prediction: str, answers: Iterable[str], scorer: str = "paper") -> float:
    if scorer == "exact":
        return exact_vqa_score(prediction, answers)
    if scorer == "paper":
        return paper_vqa_score(prediction, answers)
    raise ValueError(f"Unsupported VQA scorer: {scorer!r}")


def sample_score(
    task_type: str,
    prediction: str,
    answers: Sequence[str],
    vqa_scorer: str = "paper",
) -> float:
    if task_type == "multiple_choice":
        pred = extract_choice(prediction)
        gt = extract_choice(answers[0] if answers else "")
        return 1.0 if pred == gt else 0.0
    return vqa_score(prediction, answers, scorer=vqa_scorer)
