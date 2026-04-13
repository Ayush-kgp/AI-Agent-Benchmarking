"""
Retriever implementations:
- BM25Retriever  : TF-IDF based sparse retrieval (used by Simple RAG)
- DenseRetriever : Sentence-transformer + FAISS (used by Agentic RAG)
Both accept a list of text chunks and return top-k relevant chunks.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _chunk_text(text: str, chunk_size: int = 200, overlap: int = 20) -> List[str]:
    """Split text into overlapping word chunks."""
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


# ---------------------------------------------------------------------------
# BM25 Retriever
# ---------------------------------------------------------------------------

class BM25Retriever:
    """Simple in-memory BM25 retriever."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: List[str] = []
        self.tokenized: List[List[str]] = []
        self.doc_freqs: List[Counter] = []
        self.idf: dict = {}
        self.avg_dl: float = 0.0

    def index(self, docs: List[str]) -> None:
        self.corpus = docs
        self.tokenized = [_tokenize(d) for d in docs]
        self.avg_dl = sum(len(t) for t in self.tokenized) / max(1, len(self.tokenized))
        self.doc_freqs = [Counter(t) for t in self.tokenized]
        # IDF
        N = len(docs)
        df: Counter = Counter()
        for tok in self.tokenized:
            df.update(set(tok))
        self.idf = {
            word: math.log((N - freq + 0.5) / (freq + 0.5) + 1)
            for word, freq in df.items()
        }

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        q_tokens = _tokenize(query)
        scores = []
        for i, (doc_freq, tokens) in enumerate(zip(self.doc_freqs, self.tokenized)):
            dl = len(tokens)
            score = 0.0
            for term in q_tokens:
                if term not in self.idf:
                    continue
                tf = doc_freq.get(term, 0)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
                score += self.idf[term] * (numerator / denominator)
            scores.append((i, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [(self.corpus[i], s) for i, s in scores[:top_k]]


# ---------------------------------------------------------------------------
# Dense Retriever
# ---------------------------------------------------------------------------

class DenseRetriever:
    """Sentence-transformer + FAISS dense retriever."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        import faiss

        self.model = SentenceTransformer(model_name)
        self.faiss = faiss
        self.index = None
        self.corpus: List[str] = []

    def index_docs(self, docs: List[str]) -> None:
        self.corpus = docs
        embeddings = self.model.encode(docs, show_progress_bar=False, batch_size=64)
        embeddings = np.array(embeddings, dtype="float32")
        dim = embeddings.shape[1]
        self.index = self.faiss.IndexFlatIP(dim)
        # normalize for cosine similarity
        self.faiss.normalize_L2(embeddings)
        self.index.add(embeddings)

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        q_emb = self.model.encode([query], show_progress_bar=False)
        q_emb = np.array(q_emb, dtype="float32")
        self.faiss.normalize_L2(q_emb)
        distances, indices = self.index.search(q_emb, top_k)
        results = []
        for idx, score in zip(indices[0], distances[0]):
            if idx != -1:
                results.append((self.corpus[idx], float(score)))
        return results


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

__all__ = ["BM25Retriever", "DenseRetriever", "_chunk_text"]
