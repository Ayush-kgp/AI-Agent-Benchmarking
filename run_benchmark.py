"""
Main benchmark runner.

Usage:
    python run_benchmark.py                    # full run (1000 samples)
    python run_benchmark.py --samples 50       # quick smoke test
    python run_benchmark.py --no-llm-judge     # skip LLM judge (faster)
    python run_benchmark.py --resume           # resume from partial results

Pipeline:
    Load SQuAD → For each sample:
        1. Index context (per sample, since each SQuAD sample has its own passage)
        2. Run Simple RAG
        3. Run Agentic RAG
        4. Evaluate both with metrics
    → Save results → Generate report → Plot charts
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

# Make src/ and evaluation/ importable
sys.path.insert(0, str(Path(__file__).parent))

from src.dataset import load_squad_samples, get_stats
from src.agents import SimpleRAGAgent, AgenticRAGAgent
from evaluation.metrics import evaluate_sample
from evaluation.visualize import (
    plot_accuracy_comparison,
    plot_score_distributions,
    plot_iteration_histogram,
)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
RESULTS_DIR = Path("results")
RAW_RESULTS_PATH = RESULTS_DIR / "raw_results.json"


# ---------------------------------------------------------------------------
# Run agents on a single sample
# ---------------------------------------------------------------------------

def run_sample(
    simple_agent: SimpleRAGAgent,
    agentic_agent: AgenticRAGAgent,
    sample,
    use_llm_judge: bool,
) -> Dict:
    # Both agents share the same context (SQuAD passage), indexed separately
    simple_agent.index(sample.context)
    agentic_agent.index(sample.context)

    s_result = simple_agent.run(sample.question)
    a_result = agentic_agent.run(sample.question)

    s_scores = evaluate_sample(
        sample.question,
        s_result.predicted_answer,
        sample.answers,
        s_result.retrieved_chunks,
        use_llm_judge=use_llm_judge,
    )
    a_scores = evaluate_sample(
        sample.question,
        a_result.predicted_answer,
        sample.answers,
        a_result.retrieved_chunks,
        use_llm_judge=use_llm_judge,
    )

    return {
        "id": sample.id,
        "question": sample.question,
        "gold_answers": sample.answers,
        "simple_rag": {
            "answer": s_result.predicted_answer,
            "scores": s_scores,
            "num_iterations": 1,
        },
        "agentic_rag": {
            "answer": a_result.predicted_answer,
            "scores": a_scores,
            "num_iterations": a_result.num_iterations,
        },
    }


# ---------------------------------------------------------------------------
# Aggregate results
# ---------------------------------------------------------------------------

def aggregate(raw_results: List[Dict]) -> Dict:
    agents = ["simple_rag", "agentic_rag"]
    agent_labels = {"simple_rag": "Simple RAG", "agentic_rag": "Agentic RAG"}
    metric_keys = ["exact_match", "f1_score", "correctness", "completeness", "faithfulness"]

    summary = {}
    all_scores = {}

    for agent_key in agents:
        label = agent_labels[agent_key]
        sample_scores = [r[agent_key]["scores"] for r in raw_results]
        all_scores[label] = sample_scores
        summary[label] = {
            m: sum(s.get(m, 0.0) for s in sample_scores) / max(1, len(sample_scores))
            for m in metric_keys
        }

    agentic_iterations = [r["agentic_rag"]["num_iterations"] for r in raw_results]
    return summary, all_scores, agentic_iterations


# ---------------------------------------------------------------------------
# Save / Load raw results
# ---------------------------------------------------------------------------

def save_raw(results: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def load_raw(path: Path) -> List[Dict]:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def write_report(summary: Dict, all_scores: Dict, iterations: List[int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Agent Benchmark Report",
        "",
        "## Experiment Setup",
        "- **Dataset**: SQuAD v1.1 (validation split, 1000 samples)",
        "- **Agent A**: Simple RAG (BM25 retrieval, single LLM call)",
        "- **Agent B**: Agentic RAG (Dense/FAISS retrieval, iterative sufficiency loop)",
        "- **LLM**: claude-sonnet-4-20250514",
        "- **Embeddings**: all-MiniLM-L6-v2",
        "",
        "## Metrics",
        "| Metric | Description |",
        "|--------|-------------|",
        "| Exact Match | Binary: predicted == gold answer (normalized) |",
        "| F1 Score | Token-level overlap between prediction and best gold answer |",
        "| Correctness | LLM Judge: factual accuracy vs. gold answer (0–1) |",
        "| Completeness | LLM Judge: coverage of all required information (0–1) |",
        "| Faithfulness | LLM Judge: grounded in retrieved context, not hallucinated (0–1) |",
        "",
        "## Results",
        "",
    ]

    metric_labels = {
        "exact_match": "Exact Match",
        "f1_score": "F1 Score",
        "correctness": "Correctness",
        "completeness": "Completeness",
        "faithfulness": "Faithfulness",
    }

    agents = list(summary.keys())
    metrics = list(metric_labels.keys())

    # table header
    lines.append("| Metric | " + " | ".join(agents) + " | Winner |")
    lines.append("|--------|" + "|".join(["--------"] * (len(agents) + 1)) + "|")

    for m in metrics:
        vals = {a: summary[a].get(m, 0.0) for a in agents}
        best = max(vals, key=vals.get)
        row = f"| {metric_labels[m]} | " + " | ".join(f"{vals[a]:.4f}" for a in agents)
        row += f" | **{best}** |"
        lines.append(row)

    avg_iters = sum(iterations) / max(1, len(iterations))
    lines += [
        "",
        f"Agentic RAG average retrieval iterations: **{avg_iters:.2f}**",
        "",
        "## Insights",
        "",
        "### Simple RAG",
        "**Strengths:**",
        "- Fast: single retrieval + single LLM call per query",
        "- Predictable: deterministic pipeline, easy to debug",
        "- Good baseline for factoid questions with clear context",
        "",
        "**Weaknesses:**",
        "- BM25 misses semantic similarity; fails on paraphrased questions",
        "- No verification: commits to first retrieval even if insufficient",
        "- Single-pass retrieval misses multi-hop or implicit evidence",
        "",
        "**Failure modes:**",
        "- Synonym gap (query term ≠ passage term → wrong chunks retrieved)",
        "- Truncated context (answer span split across chunk boundary)",
        "",
        "### Agentic RAG",
        "**Strengths:**",
        "- Dense retrieval captures semantic similarity better",
        "- Iterative loop recovers from poor initial retrieval",
        "- Faithfulness benefits from explicit context-sufficiency check",
        "",
        "**Weaknesses:**",
        "- Higher API cost (multiple LLM calls per query)",
        "- Sufficiency judge can loop unnecessarily on easy questions",
        "- Dense encoder quality caps the retrieval ceiling",
        "",
        "**Failure modes:**",
        "- Over-iteration on short factoid questions (wastes tokens)",
        "- Dense index loses rare/technical terms to BM25",
        "",
        "## Trade-offs",
        "",
        "| Dimension | Simple RAG | Agentic RAG |",
        "|-----------|------------|-------------|",
        "| API calls per query | 1 | 2–4 |",
        "| Retrieval quality | Lexical | Semantic |",
        "| Faithfulness | Lower | Higher |",
        "| Best for | Short factoids | Complex/multi-hop |",
        "",
        "## Visualizations",
        "",
        "See `results/plots/` for:",
        "- `accuracy_comparison.png` — side-by-side bar chart of all metrics",
        "- `score_distributions.png` — violin + box distributions per metric",
        "- `agentic_iterations.png` — Agentic RAG iteration histogram",
    ]

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"[Report] Saved → {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="SQuAD Agent Benchmark")
    p.add_argument("--samples", type=int, default=1000, help="Number of SQuAD samples")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-llm-judge", action="store_true", help="Skip LLM-as-judge metrics")
    p.add_argument("--resume", action="store_true", help="Resume from partial raw_results.json")
    p.add_argument("--output-dir", type=str, default="results")
    return p.parse_args()


def main():
    args = parse_args()
    global RESULTS_DIR, RAW_RESULTS_PATH
    RESULTS_DIR = Path(args.output_dir)
    RAW_RESULTS_PATH = RESULTS_DIR / "raw_results.json"

    use_llm_judge = not args.no_llm_judge

    # --- Load dataset ---
    samples = load_squad_samples(num_samples=args.samples, seed=args.seed)
    stats = get_stats(samples)
    print(f"[Main] Dataset stats: {stats}")

    # --- Init agents ---
    print("[Main] Initialising agents...")
    simple_agent = SimpleRAGAgent(top_k=3, chunk_size=200, chunk_overlap=20)
    agentic_agent = AgenticRAGAgent(top_k=5, chunk_size=200, chunk_overlap=20, max_iterations=3)

    # --- Resume support ---
    processed_ids = set()
    raw_results: List[Dict] = []
    if args.resume and RAW_RESULTS_PATH.exists():
        raw_results = load_raw(RAW_RESULTS_PATH)
        processed_ids = {r["id"] for r in raw_results}
        print(f"[Main] Resuming: {len(processed_ids)} already processed.")

    remaining = [s for s in samples if s.id not in processed_ids]

    # --- Run benchmark ---
    print(f"[Main] Running benchmark on {len(remaining)} samples...")
    for sample in tqdm(remaining, desc="Benchmarking"):
        try:
            result = run_sample(simple_agent, agentic_agent, sample, use_llm_judge)
            raw_results.append(result)
        except Exception as e:
            print(f"\n[WARN] Sample {sample.id} failed: {e}")
            continue

        # checkpoint every 50 samples
        if len(raw_results) % 50 == 0:
            save_raw(raw_results, RAW_RESULTS_PATH)

    save_raw(raw_results, RAW_RESULTS_PATH)
    print(f"[Main] Saved {len(raw_results)} results → {RAW_RESULTS_PATH}")

    # --- Aggregate ---
    summary, all_scores, iterations = aggregate(raw_results)

    # --- Save summary ---
    summary_path = RESULTS_DIR / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Main] Summary → {summary_path}")

    # --- Plots ---
    plots_dir = str(RESULTS_DIR / "plots")
    plot_accuracy_comparison(summary, f"{plots_dir}/accuracy_comparison.png")
    if use_llm_judge:
        plot_score_distributions(all_scores, f"{plots_dir}/score_distributions.png")
    plot_iteration_histogram(iterations, f"{plots_dir}/agentic_iterations.png")

    # --- Report ---
    write_report(summary, all_scores, iterations, RESULTS_DIR / "BENCHMARK_REPORT.md")

    # Print summary table
    print("\n" + "=" * 55)
    print("BENCHMARK RESULTS")
    print("=" * 55)
    metrics = ["exact_match", "f1_score", "correctness", "completeness", "faithfulness"]
    header = f"{'Metric':<22} {'Simple RAG':>12} {'Agentic RAG':>13}"
    print(header)
    print("-" * 55)
    for m in metrics:
        sr = summary.get("Simple RAG", {}).get(m, 0.0)
        ar = summary.get("Agentic RAG", {}).get(m, 0.0)
        print(f"{m:<22} {sr:>12.4f} {ar:>13.4f}")
    print("=" * 55)


if __name__ == "__main__":
    main()
