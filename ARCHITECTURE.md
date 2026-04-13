# Architecture Overview

## Simple RAG

```
Query
  │
  ▼
BM25 Index (TF-IDF, k1=1.5, b=0.75)
  │  top-3 chunks (200 words each, 20-word overlap)
  ▼
Prompt Assembly
  │  "Context: <chunks>\n\nQuestion: <q>\n\nAnswer:"
  ▼
Claude (claude-sonnet-4-20250514)
  │  max_tokens=512
  ▼
Answer
```

**Key design choices:**
- BM25 is deterministic and requires no embedding model
- Single LLM call keeps latency and cost minimal
- Chunk boundaries at 200 words balance context window use vs. relevance precision

---

## Agentic RAG

```
Query
  │
  ▼
Dense Index (FAISS IndexFlatIP, all-MiniLM-L6-v2 embeddings)
  │  top-5 chunks
  ▼
Sufficiency Check (Claude)
  │  "Is this context enough to answer the question?"
  │  → JSON: {sufficient, reason, refined_query}
  ├── YES → proceed to answer
  └── NO  → refined_query
              │
              ▼
           Re-Retrieve (up to 3 total iterations)
              │  accumulated unique chunks
              ▼
           Answer Generation (Claude)
```

**Key design choices:**
- FAISS IndexFlatIP with L2-normalized vectors = cosine similarity
- Accumulated chunk pool ensures later iterations add new evidence
- `max_iterations=3` caps cost while allowing recovery from bad initial retrieval
- Sufficiency check returns a refined query to guide the next retrieval

---

## Evaluation Pipeline

```
For each sample:
    ┌─────────────────────────────────────────────┐
    │  Index context → Run Simple RAG → Score      │
    │  Index context → Run Agentic RAG → Score     │
    └─────────────────────────────────────────────┘
         │
         ▼
    Checkpoint every 50 samples (raw_results.json)
         │
         ▼
    Aggregate → Summary JSON
         │
         ├── Accuracy Comparison Chart (matplotlib)
         ├── Score Distribution Chart (violin + box)
         ├── Iteration Histogram (Agentic RAG)
         └── BENCHMARK_REPORT.md
```

---

## LLM-as-Judge Protocol

Each sample gets one judge call with this schema:

```json
{
  "correctness": 0.0–1.0,
  "completeness": 0.0–1.0,
  "faithfulness": 0.0–1.0,
  "reasoning": "one sentence"
}
```

The judge receives: question, gold answers, predicted answer, and retrieved context (truncated to 1500 chars).

---

## Data Flow

```
SQuAD v1.1 (HuggingFace Datasets)
    └── load_squad_samples(n=1000, seed=42)
            └── QASample(id, question, context, answers, title)
                    ├── SimpleRAGAgent.index(context)
                    │       └── BM25Retriever.index(chunks)
                    └── AgenticRAGAgent.index(context)
                            └── DenseRetriever.index_docs(chunks)
```
