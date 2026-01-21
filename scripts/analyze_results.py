#!/usr/bin/env python3
"""
Analyze and visualize cryptics eval results.

This script loads Inspect AI eval logs from a manifest file and creates
visualizations comparing:
- Reasoning vs non-reasoning models
- Model size tiers
- Performance across difficulty levels (word frequency)

Usage:
    python scripts/analyze_results.py --manifest results/comparison_20260121.json
    python scripts/analyze_results.py --manifest results/comparison.json --output results/plot.png
"""

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd

# Try importing visualization libraries
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Note: Install matplotlib for visualizations: uv add matplotlib")


def load_eval_file(eval_file: Path) -> dict | None:
    """Load a single .eval file and extract results."""
    try:
        with zipfile.ZipFile(eval_file, 'r') as zf:
            if 'header.json' not in zf.namelist():
                return None
            with zf.open('header.json') as f:
                data = json.load(f)
        
        eval_info = data.get("eval", {})
        results_info = data.get("results", {})
        
        # Get accuracy from scores
        scores = results_info.get("scores", [])
        accuracy = None
        for score in scores:
            if score.get("name") == "exact":
                metrics = score.get("metrics", {})
                accuracy = metrics.get("mean", {}).get("value")
                break
        
        return {
            "model_id": eval_info.get("model", ""),
            "task": eval_info.get("task", ""),
            "accuracy": accuracy,
            "samples": results_info.get("completed_samples", 0),
            "timestamp": eval_info.get("created", ""),
        }
    except Exception as e:
        print(f"Error loading {eval_file}: {e}")
        return None


def load_from_manifest(manifest_path: Path) -> pd.DataFrame:
    """Load eval results from a manifest file created by run_model_comparison.py."""
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
    
    results = []
    for run in manifest.get("runs", []):
        if not run.get("success") or not run.get("eval_file"):
            continue
        
        eval_file = Path(run["eval_file"])
        if not eval_file.exists():
            print(f"Warning: Eval file not found: {eval_file}")
            continue
        
        eval_data = load_eval_file(eval_file)
        if eval_data is None or eval_data["accuracy"] is None:
            continue
        
        results.append({
            "file": eval_file.name,
            "model_id": run["model_id"],
            "model_name": run["model_name"],
            "category": run["category"],
            "size": run["size"],
            "task": run["task"],
            "difficulty": run["difficulty"],
            "accuracy": eval_data["accuracy"],
            "samples": eval_data["samples"],
            "timestamp": eval_data["timestamp"],
        })
    
    return pd.DataFrame(results)


def print_summary(df: pd.DataFrame, config: dict = None):
    """Print a text summary of results."""
    if df.empty:
        print("No results found.")
        return
    
    print("\n" + "="*70)
    print("CRYPTICS EVAL RESULTS SUMMARY")
    if config:
        print(f"Samples per eval: {config.get('limit', 'N/A')}, Seed: {config.get('seed', 'N/A')}")
    print("="*70)
    
    # Filter to full_clue task for overall metrics
    df_full = df[df["task"] == "cryptics_full_clue"]
    
    # Overall by model (full clue only)
    print("\n[Accuracy by Model]")
    print("-"*50)
    if not df_full.empty:
        model_summary = df_full.groupby("model_name").agg(
            accuracy=("accuracy", "mean"),
            samples=("samples", "sum")
        )
        model_summary = model_summary.sort_values("accuracy", ascending=False)
        for model, row in model_summary.iterrows():
            print(f"  {model:25s} {row['accuracy']*100:5.1f}%  ({int(row['samples'])} samples)")
    else:
        print("  No full_clue results found")
    
    # By category (reasoning vs non-reasoning) - full clue only
    print("\n[Reasoning vs Non-Reasoning]")
    print("-"*50)
    if not df_full.empty:
        cat_summary = df_full.groupby("category").agg(
            accuracy=("accuracy", "mean"),
            samples=("samples", "sum")
        )
        for cat, row in cat_summary.iterrows():
            print(f"  {cat:15s} {row['accuracy']*100:5.1f}%  ({int(row['samples'])} samples)")
    
    # By size tier - full clue only
    print("\n[By Model Size]")
    print("-"*50)
    if not df_full.empty:
        size_summary = df_full.groupby("size").agg(
            accuracy=("accuracy", "mean"),
            samples=("samples", "sum")
        )
        for size, row in size_summary.iterrows():
            print(f"  {size:15s} {row['accuracy']*100:5.1f}%  ({int(row['samples'])} samples)")
    
    # By difficulty (uses filtered tasks: easy/medium/hard)
    print("\n[By Difficulty (word frequency)]")
    print("-"*50)
    diff_order = ["easy", "medium", "hard"]
    df_difficulty = df[df["difficulty"].isin(diff_order)]
    if not df_difficulty.empty:
        diff_summary = df_difficulty.groupby("difficulty").agg(
            accuracy=("accuracy", "mean"),
            samples=("samples", "sum")
        )
        for diff in diff_order:
            if diff in diff_summary.index:
                row = diff_summary.loc[diff]
                print(f"  {diff:15s} {row['accuracy']*100:5.1f}%  ({int(row['samples'])} samples)")
    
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
    if cols:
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
        "reasoning": "#2ecc71",      # green
        "non-reasoning": "#3498db",  # blue
        "unknown": "#95a5a6",       # gray
    }
    
    # 1. Overall accuracy by model (full clue only)
    ax1 = axes[0, 0]
    df_full = df[df["task"] == "cryptics_full_clue"]
    if not df_full.empty:
        model_acc = df_full.groupby(["model_name", "category"])["accuracy"].mean().reset_index()
        model_acc = model_acc.sort_values("accuracy", ascending=True)
        bars = ax1.barh(model_acc["model_name"], model_acc["accuracy"] * 100,
                        color=[colors.get(c, "#95a5a6") for c in model_acc["category"]])
        ax1.set_xlabel("Accuracy (%)")
        ax1.set_title("Overall Accuracy by Model")
        ax1.set_xlim(0, 100)
        for bar, acc in zip(bars, model_acc["accuracy"]):
            ax1.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                    f'{acc*100:.1f}%', va='center', fontsize=9)
    
    # 2. Reasoning vs Non-Reasoning by difficulty
    ax2 = axes[0, 1]
    diff_order = ["easy", "medium", "hard"]
    pivot = df[df["difficulty"].isin(diff_order)].pivot_table(
        values="accuracy", index="difficulty", columns="category", aggfunc="mean"
    )
    if not pivot.empty:
        pivot = pivot.reindex(diff_order)
        pivot.plot(kind="bar", ax=ax2, color=[colors.get(c, "#95a5a6") for c in pivot.columns])
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_title("Reasoning vs Non-Reasoning by Difficulty")
        ax2.set_xticklabels(diff_order, rotation=0)
        ax2.set_ylim(0, 1)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.0f}%'))
        ax2.legend(title="Category")
    
    # 3. Model size comparison (full clue only)
    ax3 = axes[1, 0]
    if not df_full.empty:
        size_pivot = df_full.pivot_table(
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
                    linestyle='--' if category == 'reasoning' else '-')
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
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Manifest JSON file from run_model_comparison.py")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output path for plot (e.g., results/comparison.png)")
    parser.add_argument("--export-csv", type=Path, default=None,
                        help="Export results to CSV")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip plotting, just print summary")
    args = parser.parse_args()
    
    # Load results from manifest
    if not args.manifest.exists():
        print(f"Manifest file not found: {args.manifest}")
        return
    
    print(f"Loading results from manifest: {args.manifest}")
    with open(args.manifest, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
    config = manifest.get("config", {})
    df = load_from_manifest(args.manifest)
    
    if df.empty:
        print("No eval results found in manifest.")
        print("Run evals first: python scripts/run_model_comparison.py --limit 100")
        return
    
    print(f"Loaded {len(df)} eval results")
    
    # Print summary
    print_summary(df, config)
    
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
