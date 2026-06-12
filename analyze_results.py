"""
analyze_results.py — Analyze and visualize the experiment results.

Loads results.csv (produced by run_experiment.py) and:
    1. Computes a pivot table of average score per strategy per category.
    2. Generates three charts saved as PNGs in results/:
         (a) bar chart of overall accuracy by strategy
         (b) heatmap of strategy performance by category
         (c) average response time by strategy
    3. Prints a human-readable summary table to the console.

Usage
-----
    python analyze_results.py
"""

from __future__ import annotations

import os
import sys

import matplotlib

# Use a non-interactive backend so this runs in headless environments (CI, etc.)
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

RESULTS_FILE = "results.csv"
OUTPUT_DIR = "results"


def load_results(path: str = RESULTS_FILE) -> pd.DataFrame:
    if not os.path.exists(path):
        print(
            f"ERROR: '{path}' not found. Run `python run_experiment.py` first.",
            file=sys.stderr,
        )
        sys.exit(1)
    return pd.read_csv(path)


def build_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """Average score per strategy (rows) per category (cols)."""
    return df.pivot_table(
        index="strategy", columns="category", values="score", aggfunc="mean"
    )


def plot_overall_accuracy(df: pd.DataFrame, out_path: str) -> None:
    """(a) Bar chart of mean score per strategy across all categories."""
    overall = df.groupby("strategy")["score"].mean().sort_values(ascending=False)

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(x=overall.index, y=overall.values, palette="viridis")
    ax.set_title("Overall Accuracy by Prompt Strategy")
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Mean Score (0-1)")
    ax.set_ylim(0, 1)
    for i, v in enumerate(overall.values):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  saved {out_path}")


def plot_heatmap(pivot: pd.DataFrame, out_path: str) -> None:
    """(b) Heatmap of strategy (rows) x category (cols) mean score."""
    plt.figure(figsize=(9, 5))
    ax = sns.heatmap(
        pivot, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, cbar_kws={"label": "Mean Score"}
    )
    ax.set_title("Strategy Performance by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Strategy")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  saved {out_path}")


def plot_response_time(df: pd.DataFrame, out_path: str) -> None:
    """(c) Bar chart of mean response time per strategy."""
    times = df.groupby("strategy")["response_time"].mean().sort_values()

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(x=times.index, y=times.values, palette="rocket")
    ax.set_title("Average Response Time by Prompt Strategy")
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Mean Response Time (seconds)")
    for i, v in enumerate(times.values):
        ax.text(i, v, f"{v:.2f}s", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  saved {out_path}")


def main() -> int:
    df = load_results()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pivot = build_pivot(df)

    print("\n=== Average Score per Strategy per Category ===")
    print(pivot.round(3).to_string())

    print("\n=== Overall Accuracy by Strategy ===")
    overall = df.groupby("strategy")["score"].mean().sort_values(ascending=False)
    print(overall.round(3).to_string())

    print("\n=== Average Response Time by Strategy (seconds) ===")
    times = df.groupby("strategy")["response_time"].mean().sort_values()
    print(times.round(3).to_string())

    print("\nGenerating charts:")
    plot_overall_accuracy(df, os.path.join(OUTPUT_DIR, "accuracy_by_strategy.png"))
    plot_heatmap(pivot, os.path.join(OUTPUT_DIR, "heatmap_by_category.png"))
    plot_response_time(df, os.path.join(OUTPUT_DIR, "response_time_by_strategy.png"))

    print(f"\nDone. Charts written to ./{OUTPUT_DIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
