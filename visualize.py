"""
Visualization module for benchmark results.
Produces:
  1. Accuracy comparison bar chart (all metrics, side-by-side)
  2. Score distribution plots (violin + box per metric per agent)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
COLORS = {
    "Simple RAG":   "#4A90D9",
    "Agentic RAG":  "#E07B3F",
}
METRICS_DISPLAY = {
    "exact_match":   "Exact Match",
    "f1_score":      "F1 Score",
    "correctness":   "Correctness\n(LLM Judge)",
    "completeness":  "Completeness\n(LLM Judge)",
    "faithfulness":  "Faithfulness\n(LLM Judge)",
}


# ---------------------------------------------------------------------------
# 1. Accuracy Comparison Bar Chart
# ---------------------------------------------------------------------------

def plot_accuracy_comparison(
    summary: Dict[str, Dict[str, float]],
    output_path: str = "results/plots/accuracy_comparison.png",
) -> None:
    """
    summary = {
        "Simple RAG":  {"exact_match": 0.42, "f1_score": 0.60, ...},
        "Agentic RAG": {"exact_match": 0.55, "f1_score": 0.71, ...},
    }
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    metrics = list(METRICS_DISPLAY.keys())
    agents = list(summary.keys())
    n_metrics = len(metrics)
    n_agents = len(agents)
    x = np.arange(n_metrics)
    bar_width = 0.32
    offsets = np.linspace(-(n_agents - 1) / 2, (n_agents - 1) / 2, n_agents) * bar_width

    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    for j, agent in enumerate(agents):
        values = [summary[agent].get(m, 0.0) for m in metrics]
        bars = ax.bar(
            x + offsets[j],
            values,
            width=bar_width,
            color=COLORS.get(agent, "#888"),
            edgecolor="white",
            linewidth=0.8,
            label=agent,
            zorder=3,
        )
        # value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#333",
            )

    # Styling
    ax.set_xticks(x)
    ax.set_xticklabels([METRICS_DISPLAY[m] for m in metrics], fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(
        "Agent Benchmark — Accuracy Comparison (SQuAD, n=1000)",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=10, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Viz] Saved accuracy comparison → {output_path}")


# ---------------------------------------------------------------------------
# 2. Score Distribution (violin + box overlay)
# ---------------------------------------------------------------------------

def plot_score_distributions(
    all_scores: Dict[str, List[Dict[str, float]]],
    output_path: str = "results/plots/score_distributions.png",
) -> None:
    """
    all_scores = {
        "Simple RAG":  [{"exact_match": 1, "f1_score": 0.8, ...}, ...],
        "Agentic RAG": [...],
    }
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    metrics = list(METRICS_DISPLAY.keys())
    agents = list(all_scores.keys())
    n_metrics = len(metrics)

    fig, axes = plt.subplots(1, n_metrics, figsize=(18, 5), sharey=False)
    fig.patch.set_facecolor("#F8F9FA")

    for ax, metric in zip(axes, metrics):
        ax.set_facecolor("#F8F9FA")
        data_groups = []
        positions = []
        for j, agent in enumerate(agents):
            vals = [s.get(metric, 0.0) for s in all_scores[agent]]
            data_groups.append(vals)
            positions.append(j + 1)

        # Violin
        parts = ax.violinplot(
            data_groups,
            positions=positions,
            showmedians=False,
            showextrema=False,
            widths=0.55,
        )
        for j, pc in enumerate(parts["bodies"]):
            agent = agents[j]
            pc.set_facecolor(COLORS.get(agent, "#888"))
            pc.set_alpha(0.45)
            pc.set_edgecolor(COLORS.get(agent, "#888"))

        # Box overlay
        bp = ax.boxplot(
            data_groups,
            positions=positions,
            widths=0.18,
            patch_artist=True,
            medianprops=dict(color="white", linewidth=2),
            whiskerprops=dict(linewidth=1.2),
            capprops=dict(linewidth=1.2),
            flierprops=dict(marker="o", markersize=3, alpha=0.3),
            zorder=5,
        )
        for j, patch in enumerate(bp["boxes"]):
            agent = agents[j]
            patch.set_facecolor(COLORS.get(agent, "#888"))
            patch.set_alpha(0.85)

        ax.set_title(METRICS_DISPLAY[metric], fontsize=10, fontweight="bold")
        ax.set_xticks(positions)
        ax.set_xticklabels(agents, fontsize=8.5, rotation=10)
        ax.set_ylim(-0.05, 1.1)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if metric == metrics[0]:
            ax.set_ylabel("Score", fontsize=10)

    # Legend
    handles = [
        mpatches.Patch(color=COLORS[a], label=a, alpha=0.8) for a in agents
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(agents), fontsize=10,
               bbox_to_anchor=(0.5, 1.04), framealpha=0.9)

    fig.suptitle(
        "Score Distributions by Agent and Metric (SQuAD, n=1000)",
        fontsize=13,
        fontweight="bold",
        y=1.09,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Viz] Saved score distributions → {output_path}")


# ---------------------------------------------------------------------------
# 3. Agentic RAG iteration distribution
# ---------------------------------------------------------------------------

def plot_iteration_histogram(
    iterations: List[int],
    output_path: str = "results/plots/agentic_iterations.png",
) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    counts = {i: iterations.count(i) for i in sorted(set(iterations))}

    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")
    ax.bar(counts.keys(), counts.values(), color=COLORS["Agentic RAG"], edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Number of Retrieval Iterations", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Agentic RAG — Retrieval Iterations per Query", fontsize=12, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Viz] Saved iteration histogram → {output_path}")


__all__ = [
    "plot_accuracy_comparison",
    "plot_score_distributions",
    "plot_iteration_histogram",
]
