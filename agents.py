"""
Agent implementations:

SimpleRAGAgent
  - Retrieves top-k chunks with BM25
  - Builds a single prompt → one Claude call → returns answer

AgenticRAGAgent
  - Retrieves top-k chunks with Dense retriever
  - Iterative loop: retrieve → verify sufficiency → refine query if needed
  - Up to max_iterations rounds before committing to an answer
  - Uses Claude as both the reasoner and the judge of sufficiency
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import anthropic

from src.retriever import BM25Retriever, DenseRetriever, _chunk_text


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_CLIENT: Optional[anthropic.Anthropic] = None


def _get_client() -> anthropic.Anthropic:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = anthropic.Anthropic()
    return _CLIENT


def _call_claude(prompt: str, system: str = "", max_tokens: int = 512) -> str:
    client = _get_client()
    messages = [{"role": "user", "content": prompt}]
    kwargs: dict = {"model": "claude-sonnet-4-20250514", "max_tokens": max_tokens, "messages": messages}
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    return resp.content[0].text.strip()


def _build_context(chunks: List[tuple]) -> str:
    """Join retrieved (chunk, score) pairs into a single context string."""
    return "\n\n---\n\n".join(c for c, _ in chunks)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class AgentResult:
    question: str
    predicted_answer: str
    retrieved_chunks: List[str]
    num_iterations: int = 1         # always 1 for Simple RAG
    agent_name: str = ""
    metadata: Dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Simple RAG
# ---------------------------------------------------------------------------

class SimpleRAGAgent:
    """
    Architecture:
        Query → BM25 Retrieve (top-k) → Prompt → LLM → Answer
    Single round trip, no iteration.
    """

    SYSTEM = (
        "You are a precise question-answering assistant. "
        "Answer the question using ONLY the provided context. "
        "Give a short, factual answer. "
        "If the context does not contain the answer, say 'I don't know'."
    )

    def __init__(self, top_k: int = 3, chunk_size: int = 200, chunk_overlap: int = 20):
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retriever = BM25Retriever()
        self._indexed_context: Optional[str] = None

    def index(self, context: str) -> None:
        """Index a document's context into chunks."""
        chunks = _chunk_text(context, self.chunk_size, self.chunk_overlap)
        self.retriever.index(chunks)
        self._indexed_context = context

    def run(self, question: str) -> AgentResult:
        retrieved = self.retriever.retrieve(question, top_k=self.top_k)
        context_text = _build_context(retrieved)

        prompt = (
            f"Context:\n{context_text}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )
        answer = _call_claude(prompt, system=self.SYSTEM)

        return AgentResult(
            question=question,
            predicted_answer=answer,
            retrieved_chunks=[c for c, _ in retrieved],
            num_iterations=1,
            agent_name="Simple RAG",
        )


# ---------------------------------------------------------------------------
# Agentic RAG
# ---------------------------------------------------------------------------

class AgenticRAGAgent:
    """
    Architecture:
        Query → Dense Retrieve → Sufficiency Check → [Refine Query → Re-Retrieve]* → Answer

    The agent iteratively:
      1. Retrieves relevant chunks
      2. Asks Claude if the context is sufficient to answer
      3. If not sufficient, generates a refined query and re-retrieves
      4. After max_iterations, commits to an answer
    """

    SYSTEM = "You are an expert research assistant that answers questions step-by-step."

    SUFFICIENCY_PROMPT = """You are evaluating whether retrieved context is sufficient to answer a question.

Question: {question}

Retrieved Context:
{context}

Is the context sufficient to answer the question accurately?
Respond with a JSON object ONLY (no markdown):
{{"sufficient": true/false, "reason": "brief explanation", "refined_query": "better search query if not sufficient"}}"""

    ANSWER_PROMPT = """Answer the question based ONLY on the provided context.
Be concise and factual. If the context is insufficient, say "I don't know".

Context:
{context}

Question: {question}

Answer:"""

    def __init__(
        self,
        top_k: int = 5,
        chunk_size: int = 200,
        chunk_overlap: int = 20,
        max_iterations: int = 3,
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_iterations = max_iterations
        self.retriever = DenseRetriever(model_name=model_name)

    def index(self, context: str) -> None:
        chunks = _chunk_text(context, self.chunk_size, self.chunk_overlap)
        self.retriever.index_docs(chunks)

    def _check_sufficiency(self, question: str, context: str) -> Dict:
        prompt = self.SUFFICIENCY_PROMPT.format(question=question, context=context)
        raw = _call_claude(prompt, max_tokens=256)
        # strip possible markdown fences
        raw = re.sub(r"```json|```", "", raw).strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # fallback: treat as sufficient so we don't loop forever
            return {"sufficient": True, "reason": "parse error", "refined_query": question}

    def run(self, question: str) -> AgentResult:
        current_query = question
        all_chunks: List[tuple] = []
        iterations = 0

        for iteration in range(self.max_iterations):
            iterations += 1
            retrieved = self.retriever.retrieve(current_query, top_k=self.top_k)
            # accumulate unique chunks
            existing = {c for c, _ in all_chunks}
            for chunk, score in retrieved:
                if chunk not in existing:
                    all_chunks.append((chunk, score))
                    existing.add(chunk)

            context_text = _build_context(retrieved)
            check = self._check_sufficiency(question, context_text)

            if check.get("sufficient", True):
                break

            refined = check.get("refined_query", "").strip()
            if refined and refined != current_query:
                current_query = refined
            else:
                break  # no better query possible

        # Final answer using all accumulated chunks
        final_context = _build_context(all_chunks[:self.top_k])
        answer_prompt = self.ANSWER_PROMPT.format(
            context=final_context, question=question
        )
        answer = _call_claude(answer_prompt, system=self.SYSTEM)

        return AgentResult(
            question=question,
            predicted_answer=answer,
            retrieved_chunks=[c for c, _ in all_chunks],
            num_iterations=iterations,
            agent_name="Agentic RAG",
            metadata={"final_query": current_query},
        )


__all__ = ["SimpleRAGAgent", "AgenticRAGAgent", "AgentResult"]
