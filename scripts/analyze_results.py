#!/usr/bin/env python3
"""
Analyze and visualize cryptics eval results.

This script loads Inspect AI eval logs and creates visualizations comparing:
- Thinking vs non-thinking models
- Model size tiers
- Performance across difficulty levels (word frequency)

Usage:
    python scripts/analyze_results.py
    python scripts/analyze_results.py --output results/comparison.png
"""

import argparse
import json
import zipfile
from pathlib import Path
from datetime import datetime

import pandas as pd

# Try importing visualization libraries
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Note: Install matplotlib for visualizations: uv add matplotlib")


# Model metadata for categorization
MODEL_INFO = {
    "openai/gpt-5.2": {"name": "GPT-5.2", "category": "thinking", "size": "frontier"},
    "openai/o3-mini": {"name": "o3-mini", "category": "thinking", "size": "small"},
    "openai/gpt-4o": {"name": "GPT-4o", "category": "non-thinking", "size": "frontier"},
    "openai/gpt-4o-mini": {"name": "GPT-4o-mini", "category": "non-thinking", "size": "small"},
    "anthropic/claude-3.5-sonnet": {"name": "Claude 3.5 Sonnet", "category": "non-thinking", "size": "frontier"},
    "anthropic/claude-3.5-haiku": {"name": "Claude 3.5 Haiku", "category": "non-thinking", "size": "small"},
    "google/gemini-pro-1.5": {"name": "Gemini 1.5 Pro", "category": "non-thinking", "size": "frontier"},
    "google/gemini-flash-1.5": {"name": "Gemini 1.5 Flash", "category": "non-thinking", "size": "small"},
}

# Task to difficulty mapping
TASK_DIFFICULTY = {
    "cryptics_full_clue": "all",
    "cryptics-full-clue": "all",
    "cryptics_common_words": "easy",
    "cryptics-common-words": "easy",
    "cryptics_rare_words": "medium",
    "cryptics-rare-words": "medium",
    "cryptics_obscure_words": "hard",
    "cryptics-obscure-words": "hard",
}


def load_eval_results(logs_dir: Path = Path("logs")) -> pd.DataFrame:
    """Load all eval results from the logs directory."""
    results = []
    
    if not logs_dir.exists():
        print(f"Logs directory not found: {logs_dir}")
        return pd.DataFrame()
    
    for eval_file in logs_dir.glob("*.eval"):
        try:
            # .eval files are ZIP archives containing header.json with eval info
            with zipfile.ZipFile(eval_file, 'r') as zf:
                if 'header.json' not in zf.namelist():
                    continue
                with zf.open('header.json') as f:
                    data = json.load(f)
            
            # Extract key information
            eval_info = data.get("eval", {})
            results_info = data.get("results", {})
            
            model_id = eval_info.get("model", "")
            # Remove openrouter/ prefix for matching
            model_key = model_id.replace("openrouter/", "")
            
            task_name = eval_info.get("task", "")
            
            # Get accuracy from scores
            scores = results_info.get("scores", [])
            accuracy = None
            for score in scores:
                if score.get("name") == "exact":
                    metrics = score.get("metrics", {})
                    accuracy = metrics.get("mean", {}).get("value")
                    break
            
            if accuracy is None:
                continue
            
            # Get model info
            model_info = MODEL_INFO.get(model_key, {
                "name": model_key,
                "category": "unknown",
                "size": "unknown"
            })
            
            results.append({
                "file": eval_file.name,
                "model_id": model_id,
                "model_name": model_info["name"],
                "category": model_info["category"],
                "size": model_info["size"],
                "task": task_name,
                "difficulty": TASK_DIFFICULTY.get(task_name, "unknown"),
                "accuracy": accuracy,
                "samples": results_info.get("completed_samples", 0),
                "timestamp": eval_info.get("created", ""),
            })
            
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Error loading {eval_file}: {e}")
            continue
    
    return pd.DataFrame(results)


def print_summary(df: pd.DataFrame):
    """Print a text summary of results."""
    if df.empty:
        print("No results found.")
        return
    
    print("\n" + "="*70)
    print("CRYPTICS EVAL RESULTS SUMMARY")
    print("="*70)
    
    # Overall by model
    print("\n[Accuracy by Model (all tasks)]")
    print("-"*50)
    model_summary = df.groupby("model_name")["accuracy"].agg(["mean", "count"])
    model_summary = model_summary.sort_values("mean", ascending=False)
    for model, row in model_summary.iterrows():
        print(f"  {model:25s} {row['mean']*100:5.1f}%  (n={int(row['count'])})")
    
    # By category (thinking vs non-thinking)
    print("\n[Thinking vs Non-Thinking]")
    print("-"*50)
    cat_summary = df.groupby("category")["accuracy"].agg(["mean", "count"])
    for cat, row in cat_summary.iterrows():
        print(f"  {cat:15s} {row['mean']*100:5.1f}%  (n={int(row['count'])})")
    
    # By size tier
    print("\n[By Model Size]")
    print("-"*50)
    size_summary = df.groupby("size")["accuracy"].agg(["mean", "count"])
    for size, row in size_summary.iterrows():
        print(f"  {size:15s} {row['mean']*100:5.1f}%  (n={int(row['count'])})")
    
    # By difficulty
    print("\n[By Difficulty (word frequency)]")
    print("-"*50)
    diff_order = ["easy", "medium", "hard", "all"]
    diff_summary = df.groupby("difficulty")["accuracy"].agg(["mean", "count"])
    for diff in diff_order:
        if diff in diff_summary.index:
            row = diff_summary.loc[diff]
            print(f"  {diff:15s} {row['mean']*100:5.1f}%  (n={int(row['count'])})")
    
    # Detailed breakdown: Model x Difficulty
    print("\n[Detailed: Model x Difficulty]")
    print("-"*70)
    pivot = df.pivot_table(
        values="accuracy", 
        index="model_name", 
        columns="difficulty",
        aggfunc="mean"
    )
    # Reorder columns
    cols = [c for c in ["easy", "medium", "hard", "all"] if c in pivot.columns]
    pivot = pivot[cols]
    pivot_pct = (pivot * 100).round(1)
    print(pivot_pct.to_string())
    
    print("\n" + "="*70)


def plot_results(df: pd.DataFrame, output_path: Path = None):
    """Create visualizations of the results."""
    if not HAS_MATPLOTLIB:
        print("Matplotlib not installed. Skipping plots.")
        return
    
    if df.empty:
        print("No data to plot.")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Cryptics Crossword Eval: Model Comparison", fontsize=14, fontweight='bold')
    
    colors = {
        "thinking": "#2ecc71",      # green
        "non-thinking": "#3498db",  # blue
        "unknown": "#95a5a6",       # gray
    }
    
    size_markers = {
        "frontier": "o",
        "small": "s",
        "unknown": "^",
    }
    
    # 1. Overall accuracy by model
    ax1 = axes[0, 0]
    model_acc = df.groupby(["model_name", "category"])["accuracy"].mean().reset_index()
    model_acc = model_acc.sort_values("accuracy", ascending=True)
    bars = ax1.barh(model_acc["model_name"], model_acc["accuracy"] * 100,
                    color=[colors.get(c, "#95a5a6") for c in model_acc["category"]])
    ax1.set_xlabel("Accuracy (%)")
    ax1.set_title("Overall Accuracy by Model")
    ax1.set_xlim(0, 100)
    # Add value labels
    for bar, acc in zip(bars, model_acc["accuracy"]):
        ax1.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                f'{acc*100:.1f}%', va='center', fontsize=9)
    
    # 2. Thinking vs Non-Thinking by difficulty
    ax2 = axes[0, 1]
    diff_order = ["easy", "medium", "hard"]
    pivot = df[df["difficulty"].isin(diff_order)].pivot_table(
        values="accuracy", index="difficulty", columns="category", aggfunc="mean"
    )
    if not pivot.empty:
        pivot = pivot.reindex(diff_order)
        pivot.plot(kind="bar", ax=ax2, color=[colors.get(c, "#95a5a6") for c in pivot.columns])
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_title("Thinking vs Non-Thinking by Difficulty")
        ax2.set_xticklabels(diff_order, rotation=0)
        ax2.set_ylim(0, 1)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.0f}%'))
        ax2.legend(title="Category")
    
    # 3. Model size comparison
    ax3 = axes[1, 0]
    size_pivot = df.pivot_table(
        values="accuracy", index="size", columns="category", aggfunc="mean"
    )
    if not size_pivot.empty:
        size_pivot.plot(kind="bar", ax=ax3, color=[colors.get(c, "#95a5a6") for c in size_pivot.columns])
        ax3.set_ylabel("Accuracy (%)")
        ax3.set_title("Accuracy by Model Size")
        ax3.set_xticklabels(ax3.get_xticklabels(), rotation=0)
        ax3.set_ylim(0, 1)
        ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.0f}%'))
        ax3.legend(title="Category")
    
    # 4. Difficulty progression by model
    ax4 = axes[1, 1]
    diff_order = ["easy", "medium", "hard"]
    for model in df["model_name"].unique():
        model_data = df[(df["model_name"] == model) & (df["difficulty"].isin(diff_order))]
        if len(model_data) >= 2:
            model_pivot = model_data.groupby("difficulty")["accuracy"].mean()
            model_pivot = model_pivot.reindex(diff_order)
            category = model_data["category"].iloc[0]
            ax4.plot(diff_order, model_pivot.values * 100, 
                    marker='o', label=model, alpha=0.7,
                    linestyle='--' if category == 'thinking' else '-')
    ax4.set_xlabel("Difficulty")
    ax4.set_ylabel("Accuracy (%)")
    ax4.set_title("Accuracy vs Difficulty by Model")
    ax4.set_ylim(0, 100)
    ax4.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {output_path}")
    else:
        plt.show()


def export_csv(df: pd.DataFrame, output_path: Path):
    """Export results to CSV for further analysis."""
    df.to_csv(output_path, index=False)
    print(f"Results exported to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze cryptics eval results")
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"),
                        help="Directory containing eval logs")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output path for plot (e.g., results/comparison.png)")
    parser.add_argument("--export-csv", type=Path, default=None,
                        help="Export results to CSV")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip plotting, just print summary")
    args = parser.parse_args()
    
    # Load results
    print(f"Loading results from {args.logs_dir}...")
    df = load_eval_results(args.logs_dir)
    
    if df.empty:
        print("No eval results found. Run some evals first:")
        print("  python scripts/run_model_comparison.py --limit 100")
        return
    
    print(f"Loaded {len(df)} eval results")
    
    # Print summary
    print_summary(df)
    
    # Export CSV if requested
    if args.export_csv:
        args.export_csv.parent.mkdir(parents=True, exist_ok=True)
        export_csv(df, args.export_csv)
    
    # Plot if not disabled
    if not args.no_plot:
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        plot_results(df, args.output)


if __name__ == "__main__":
    main()
