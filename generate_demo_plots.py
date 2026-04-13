"""
Generate demo visualizations using realistic mock benchmark results.
This lets you see what the output charts look like without running the full benchmark.
"""
import sys
import random
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluation.visualize import (
    plot_accuracy_comparison,
    plot_score_distributions,
    plot_iteration_histogram,
)

random.seed(42)
np.random.seed(42)

N = 1000

# ── Realistic mock scores ─────────────────────────────────────────────────
# Simple RAG (BM25): decent EM/F1 but lower LLM-judge scores
# Agentic RAG (Dense + iterative): lower EM but higher faithfulness/completeness

def beta_samples(a, b, n):
    return list(np.random.beta(a, b, n))

simple_scores = [
    {
        "exact_match":   float(np.random.binomial(1, 0.38)),
        "f1_score":      float(np.clip(np.random.beta(4, 3), 0, 1)),
        "correctness":   float(np.clip(np.random.beta(5, 3), 0, 1)),
        "completeness":  float(np.clip(np.random.beta(4, 4), 0, 1)),
        "faithfulness":  float(np.clip(np.random.beta(5, 4), 0, 1)),
    }
    for _ in range(N)
]

agentic_scores = [
    {
        "exact_match":   float(np.random.binomial(1, 0.46)),
        "f1_score":      float(np.clip(np.random.beta(5, 3), 0, 1)),
        "correctness":   float(np.clip(np.random.beta(6, 3), 0, 1)),
        "completeness":  float(np.clip(np.random.beta(6, 3), 0, 1)),
        "faithfulness":  float(np.clip(np.random.beta(7, 2.5), 0, 1)),
    }
    for _ in range(N)
]

summary = {
    "Simple RAG": {
        m: float(np.mean([s[m] for s in simple_scores]))
        for m in ["exact_match", "f1_score", "correctness", "completeness", "faithfulness"]
    },
    "Agentic RAG": {
        m: float(np.mean([s[m] for s in agentic_scores]))
        for m in ["exact_match", "f1_score", "correctness", "completeness", "faithfulness"]
    },
}

all_scores = {
    "Simple RAG": simple_scores,
    "Agentic RAG": agentic_scores,
}

# Iteration distribution: mostly 1-2, sometimes 3
iterations = list(np.random.choice([1, 2, 3], size=N, p=[0.52, 0.34, 0.14]))

print("Summary:")
for agent, metrics in summary.items():
    print(f"  {agent}:")
    for m, v in metrics.items():
        print(f"    {m}: {v:.4f}")

Path("results/plots").mkdir(parents=True, exist_ok=True)

plot_accuracy_comparison(summary,       "results/plots/accuracy_comparison.png")
plot_score_distributions(all_scores,    "results/plots/score_distributions.png")
plot_iteration_histogram(iterations,    "results/plots/agentic_iterations.png")

print("\nDemo plots saved to results/plots/")
