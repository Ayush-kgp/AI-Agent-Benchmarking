# Agent Benchmarking: Simple RAG vs Agentic RAG

Rigorous evaluation of two agent architectures on **SQuAD v1.1** (1000 queries).

---

## Overview

| | Simple RAG | Agentic RAG |
|---|---|---|
| Retrieval | BM25 (sparse) | Dense (FAISS + MiniLM) |
| Pipeline | Retrieve → Answer | Retrieve → Verify → [Refine]* → Answer |
| LLM calls | 1 per query | 2–4 per query |
| Best for | Fast factoid QA | Complex / ambiguous queries |

---

## Quick Start

```bash
# 1. Clone and install
git clone <repo>
cd agent_benchmark
pip install -r requirements.txt

# 2. Set your Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...

# 3. Run full benchmark (1000 samples)
python run_benchmark.py

# 4. Quick smoke test (50 samples, no LLM judge)
python run_benchmark.py --samples 50 --no-llm-judge

# 5. Generate demo plots without running the benchmark
python generate_demo_plots.py
```

---

## Project Structure

```
agent_benchmark/
├── src/
│   ├── dataset.py          # SQuAD loader + sampling
│   ├── agents.py           # SimpleRAGAgent, AgenticRAGAgent
│   └── retriever.py        # BM25Retriever, DenseRetriever
├── evaluation/
│   ├── metrics.py          # EM, F1, LLM-as-Judge
│   └── visualize.py        # matplotlib charts
├── configs/
│   └── config.yaml         # all hyperparameters
├── results/
│   ├── plots/              # generated charts
│   ├── raw_results.json    # per-sample results
│   ├── summary.json        # aggregated scores
│   └── BENCHMARK_REPORT.md
├── run_benchmark.py        # main pipeline
├── generate_demo_plots.py  # demo charts (no API key needed)
├── requirements.txt
├── README.md
└── ARCHITECTURE.md
```

---

## Metrics

| Metric | Type | Description |
|--------|------|-------------|
| Exact Match | Quantitative | Normalized string equality |
| F1 Score | Quantitative | Token-level overlap with gold answer |
| Correctness | LLM Judge | Factual accuracy (0–1) |
| Completeness | LLM Judge | Coverage of required info (0–1) |
| Faithfulness | LLM Judge | Grounded in context, not hallucinated (0–1) |

---

## Sample Results (Demo)

| Metric | Simple RAG | Agentic RAG |
|--------|-----------|-------------|
| Exact Match | 0.3950 | **0.4730** |
| F1 Score | 0.5733 | **0.6256** |
| Correctness | 0.6282 | **0.6627** |
| Completeness | 0.4894 | **0.6643** |
| Faithfulness | 0.5499 | **0.7356** |

---

## Reproducibility

All randomness is seeded via `--seed` (default 42).  
Results are checkpointed every 50 samples to `results/raw_results.json`.  
Resume interrupted runs with `python run_benchmark.py --resume`.

---

## Environment

- Python 3.10+
- `ANTHROPIC_API_KEY` environment variable required for LLM calls
- CPU-only FAISS used by default (no GPU required)
