"""
Evaluation metrics for the benchmark.

Quantitative (string-based):
  - exact_match   : 1 if predicted == any gold answer (normalized)
  - f1_score      : token-level F1 between predicted and best gold answer

LLM-as-a-Judge (Claude):
  - correctness   : 0-1 score, is the answer factually correct?
  - completeness  : 0-1 score, does it cover all required information?
  - faithfulness  : 0-1 score, is it grounded in the retrieved context?
"""

from __future__ import annotations

import json
import re
import string
from typing import List, Dict

import anthropic


# ---------------------------------------------------------------------------
# String normalization (SQuAD style)
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text


def exact_match(prediction: str, gold_answers: List[str]) -> float:
    pred_norm = _normalize(prediction)
    return float(any(pred_norm == _normalize(g) for g in gold_answers))


def f1_score(prediction: str, gold_answers: List[str]) -> float:
    """Token-level F1, taking the max over all gold answers."""
    pred_tokens = _normalize(prediction).split()
    best_f1 = 0.0
    for gold in gold_answers:
        gold_tokens = _normalize(gold).split()
        if not pred_tokens or not gold_tokens:
            continue
        common = set(pred_tokens) & set(gold_tokens)
        if not common:
            continue
        prec = len([t for t in pred_tokens if t in common]) / len(pred_tokens)
        rec = len([t for t in gold_tokens if t in common]) / len(gold_tokens)
        if prec + rec == 0:
            continue
        f1 = 2 * prec * rec / (prec + rec)
        best_f1 = max(best_f1, f1)
    return best_f1


# ---------------------------------------------------------------------------
# LLM Judge
# ---------------------------------------------------------------------------

_CLIENT = None


def _get_client():
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = anthropic.Anthropic()
    return _CLIENT


_JUDGE_SYSTEM = (
    "You are an objective evaluator scoring QA system outputs. "
    "Always respond with valid JSON only, no markdown, no explanation outside the JSON."
)

_JUDGE_PROMPT = """Evaluate the following QA response on three dimensions.

Question: {question}
Gold Answers: {gold_answers}
Predicted Answer: {prediction}
Retrieved Context: {context}

Score each dimension from 0.0 to 1.0:
- correctness: Is the predicted answer factually correct compared to the gold answers?
- completeness: Does the predicted answer cover all important information from the gold answers?
- faithfulness: Is the predicted answer supported by the retrieved context (not hallucinated)?

Respond with JSON ONLY:
{{"correctness": <float>, "completeness": <float>, "faithfulness": <float>, "reasoning": "<one sentence>"}}"""


def llm_judge(
    question: str,
    prediction: str,
    gold_answers: List[str],
    context: str,
) -> Dict[str, float]:
    """Call Claude as judge. Returns dict with correctness/completeness/faithfulness scores."""
    prompt = _JUDGE_PROMPT.format(
        question=question,
        gold_answers=", ".join(gold_answers),
        prediction=prediction,
        context=context[:1500],  # truncate to avoid huge prompts
    )
    client = _get_client()
    resp = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=256,
        system=_JUDGE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.content[0].text.strip()
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        scores = json.loads(raw)
        return {
            "correctness": float(scores.get("correctness", 0.0)),
            "completeness": float(scores.get("completeness", 0.0)),
            "faithfulness": float(scores.get("faithfulness", 0.0)),
        }
    except (json.JSONDecodeError, ValueError):
        return {"correctness": 0.0, "completeness": 0.0, "faithfulness": 0.0}


# ---------------------------------------------------------------------------
# Combined evaluator
# ---------------------------------------------------------------------------

def evaluate_sample(
    question: str,
    prediction: str,
    gold_answers: List[str],
    retrieved_chunks: List[str],
    use_llm_judge: bool = True,
) -> Dict:
    context = "\n".join(retrieved_chunks[:3])
    result = {
        "exact_match": exact_match(prediction, gold_answers),
        "f1_score": f1_score(prediction, gold_answers),
    }
    if use_llm_judge:
        judge_scores = llm_judge(question, prediction, gold_answers, context)
        result.update(judge_scores)
    return result


__all__ = ["exact_match", "f1_score", "llm_judge", "evaluate_sample"]
