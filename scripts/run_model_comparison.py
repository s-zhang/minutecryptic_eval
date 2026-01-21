#!/usr/bin/env python3
"""
Run cryptics eval across multiple models and difficulty levels.

This script systematically runs the eval across a matrix of:
- Models (thinking vs non-thinking, different sizes)
- Difficulty levels (based on word frequency)

Usage:
    python scripts/run_model_comparison.py --limit 100
    python scripts/run_model_comparison.py --limit 500 --models gpt-5.2 gpt-4o
"""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Model configurations: (display_name, openrouter_id, category, size_tier)
MODELS = [
    # Thinking models (reasoning)
    ("GPT-5.2", "openrouter/openai/gpt-5.2", "thinking", "frontier"),
    ("o3-mini", "openrouter/openai/o3-mini", "thinking", "small"),
    
    # Non-thinking frontier models
    ("GPT-4o", "openrouter/openai/gpt-4o", "non-thinking", "frontier"),
    ("Claude 3.5 Sonnet", "openrouter/anthropic/claude-3.5-sonnet", "non-thinking", "frontier"),
    ("Gemini 1.5 Pro", "openrouter/google/gemini-pro-1.5", "non-thinking", "frontier"),
    
    # Smaller/cheaper models
    ("GPT-4o-mini", "openrouter/openai/gpt-4o-mini", "non-thinking", "small"),
    ("Claude 3.5 Haiku", "openrouter/anthropic/claude-3.5-haiku", "non-thinking", "small"),
    ("Gemini 1.5 Flash", "openrouter/google/gemini-flash-1.5", "non-thinking", "small"),
]

# Tasks to run (difficulty levels)
TASKS = [
    ("cryptics_full_clue", "all"),
    ("cryptics_common_words", "easy"),
    ("cryptics_rare_words", "medium"),
    ("cryptics_obscure_words", "hard"),
]


def run_eval(model_id: str, task: str, limit: int, seed: int) -> bool:
    """Run a single eval and return success status."""
    cmd = [
        "uv", "run", "inspect", "eval",
        f"evals/cryptics_eval.py@{task}",
        "--model", model_id,
        "--limit", str(limit),
        "--sample-shuffle", str(seed),  # Shuffle with fixed seed ensures same samples across models
    ]
    
    print(f"\n{'='*60}")
    print(f"Running: {model_id} on {task} (limit={limit})")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(cmd, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Eval failed with exit code {e.returncode}")
        return False
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Run model comparison evals")
    parser.add_argument("--limit", type=int, default=100,
                        help="Number of samples per eval (default: 100)")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Specific models to run (by short name, e.g., 'gpt-5.2 gpt-4o')")
    parser.add_argument("--tasks", nargs="+", default=None,
                        help="Specific tasks to run (e.g., 'cryptics_full_clue')")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without running")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sample shuffling (default: 42). "
                             "Use same seed across runs for fair comparison.")
    args = parser.parse_args()
    
    # Filter models if specified
    models_to_run = MODELS
    if args.models:
        models_to_run = [m for m in MODELS 
                        if any(name.lower() in m[0].lower() or name.lower() in m[1].lower() 
                               for name in args.models)]
        if not models_to_run:
            print(f"No models matched: {args.models}")
            print(f"Available: {[m[0] for m in MODELS]}")
            sys.exit(1)
    
    # Filter tasks if specified
    tasks_to_run = TASKS
    if args.tasks:
        tasks_to_run = [t for t in TASKS if t[0] in args.tasks]
        if not tasks_to_run:
            print(f"No tasks matched: {args.tasks}")
            print(f"Available: {[t[0] for t in TASKS]}")
            sys.exit(1)
    
    # Summary
    print(f"\n{'#'*60}")
    print(f"# Model Comparison Eval")
    print(f"# Started: {datetime.now().isoformat()}")
    print(f"# Models: {len(models_to_run)}")
    print(f"# Tasks: {len(tasks_to_run)}")
    print(f"# Samples per eval: {args.limit}")
    print(f"# Sample seed: {args.seed} (ensures same samples across models)")
    print(f"# Total evals: {len(models_to_run) * len(tasks_to_run)}")
    print(f"{'#'*60}")
    
    if args.dry_run:
        print("\n[DRY RUN] Commands that would be executed:\n")
        for model_name, model_id, category, size in models_to_run:
            for task, difficulty in tasks_to_run:
                print(f"  uv run inspect eval evals/cryptics_eval.py@{task} "
                      f"--model {model_id} --limit {args.limit} --sample-shuffle {args.seed}")
        return
    
    # Run all combinations
    results = []
    for model_name, model_id, category, size in models_to_run:
        for task, difficulty in tasks_to_run:
            success = run_eval(model_id, task, args.limit, args.seed)
            results.append({
                "model": model_name,
                "model_id": model_id,
                "category": category,
                "size": size,
                "task": task,
                "difficulty": difficulty,
                "success": success,
            })
    
    # Summary
    print(f"\n{'#'*60}")
    print(f"# Completed: {datetime.now().isoformat()}")
    print(f"# Successful: {sum(r['success'] for r in results)}/{len(results)}")
    print(f"{'#'*60}")
    print("\nView results with: uv run inspect view")


if __name__ == "__main__":
    main()
