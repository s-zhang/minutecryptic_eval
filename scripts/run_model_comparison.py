#!/usr/bin/env python3
"""
Run cryptics eval across multiple models and difficulty levels.

This script systematically runs the eval across a matrix of:
- Models (reasoning vs non-reasoning, different sizes)
- Difficulty levels (based on word frequency)

Outputs a manifest JSON file that analyze_results.py uses to know which
eval files to analyze together.

Usage:
    python scripts/run_model_comparison.py --limit 100
    python scripts/run_model_comparison.py --limit 500 --models gpt-5.2-pro claude-opus
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Model configurations: (display_name, openrouter_id, category, size_tier)
MODELS = [
    # Reasoning large
    ("GPT-5.2 Pro", "openrouter/openai/gpt-5.2-pro", "reasoning", "large"),
    ("Claude Opus 4.5", "openrouter/anthropic/claude-opus-4.5", "reasoning", "large"),
    ("Gemini 3 Pro", "openrouter/google/gemini-3-pro-preview", "reasoning", "large"),
    
    # Non-reasoning large
    ("GPT-4.1", "openrouter/openai/gpt-4.1", "non-reasoning", "large"),
    ("Claude Sonnet 4.5", "openrouter/anthropic/claude-sonnet-4.5", "non-reasoning", "large"),
    ("Gemini 3 Flash", "openrouter/google/gemini-3-flash-preview", "non-reasoning", "large"),
    
    # Small
    ("GPT-5 Nano", "openrouter/openai/gpt-5-nano", "non-reasoning", "small"),
    ("Claude Haiku 4.5", "openrouter/anthropic/claude-haiku-4.5", "non-reasoning", "small"),
    ("Gemini 2.5 Flash Lite", "openrouter/google/gemini-2.5-flash-lite", "non-reasoning", "small"),
]

# Tasks to run (difficulty levels)
TASKS = [
    ("cryptics_full_clue", "all"),
    ("cryptics_common_words", "easy"),
    ("cryptics_rare_words", "medium"),
    ("cryptics_obscure_words", "hard"),
]

LOGS_DIR = Path("logs")
RESULTS_DIR = Path("results")


def get_latest_eval_file() -> Path | None:
    """Get the most recently created .eval file in logs directory."""
    if not LOGS_DIR.exists():
        return None
    eval_files = list(LOGS_DIR.glob("*.eval"))
    if not eval_files:
        return None
    return max(eval_files, key=lambda f: f.stat().st_mtime)


def run_eval(model_id: str, task: str, limit: int, seed: int) -> tuple[bool, Path | None]:
    """Run a single eval and return (success, eval_file_path)."""
    cmd = [
        "uv", "run", "inspect", "eval",
        f"evals/cryptics_eval.py@{task}",
        "--model", model_id,
        "--limit", str(limit),
        "--sample-shuffle", str(seed),
    ]
    
    print(f"\n{'='*60}")
    print(f"Running: {model_id} on {task} (limit={limit})")
    print(f"{'='*60}")
    
    # Get timestamp before running to find new file
    before_files = set(LOGS_DIR.glob("*.eval")) if LOGS_DIR.exists() else set()
    
    try:
        subprocess.run(cmd, check=True)
        
        # Find the new eval file
        after_files = set(LOGS_DIR.glob("*.eval")) if LOGS_DIR.exists() else set()
        new_files = after_files - before_files
        
        if new_files:
            eval_file = max(new_files, key=lambda f: f.stat().st_mtime)
            return True, eval_file
        else:
            # Fallback to latest file
            return True, get_latest_eval_file()
            
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Eval failed with exit code {e.returncode}")
        return False, None
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Run model comparison evals")
    parser.add_argument("--limit", type=int, default=100,
                        help="Number of samples per eval (default: 100)")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Specific models to run (by short name, e.g., 'gpt-5.2-pro claude-opus')")
    parser.add_argument("--tasks", nargs="+", default=None,
                        help="Specific tasks to run (e.g., 'cryptics_full_clue')")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without running")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sample shuffling (default: 42). "
                             "Use same seed across runs for fair comparison.")
    parser.add_argument("--output", type=str, default=None,
                        help="Output manifest filename (default: auto-generated timestamp)")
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
    
    # Generate output filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output:
        manifest_filename = args.output if args.output.endswith('.json') else f"{args.output}.json"
    else:
        manifest_filename = f"comparison_{timestamp}.json"
    
    # Summary
    print(f"\n{'#'*60}")
    print(f"# Model Comparison Eval")
    print(f"# Started: {datetime.now().isoformat()}")
    print(f"# Models: {len(models_to_run)}")
    print(f"# Tasks: {len(tasks_to_run)}")
    print(f"# Samples per eval: {args.limit}")
    print(f"# Sample seed: {args.seed} (ensures same samples across models)")
    print(f"# Total evals: {len(models_to_run) * len(tasks_to_run)}")
    print(f"# Output: results/{manifest_filename}")
    print(f"{'#'*60}")
    
    if args.dry_run:
        print("\n[DRY RUN] Commands that would be executed:\n")
        for model_name, model_id, category, size in models_to_run:
            for task, difficulty in tasks_to_run:
                print(f"  uv run inspect eval evals/cryptics_eval.py@{task} "
                      f"--model {model_id} --limit {args.limit} --sample-shuffle {args.seed}")
        return
    
    # Ensure results directory exists
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Run all combinations and collect results
    started_at = datetime.now().isoformat()
    eval_runs = []
    
    for model_name, model_id, category, size in models_to_run:
        for task, difficulty in tasks_to_run:
            success, eval_file = run_eval(model_id, task, args.limit, args.seed)
            
            run_info = {
                "model_name": model_name,
                "model_id": model_id,
                "category": category,
                "size": size,
                "task": task,
                "difficulty": difficulty,
                "success": success,
                "eval_file": str(eval_file) if eval_file else None,
            }
            eval_runs.append(run_info)
    
    # Create manifest
    manifest = {
        "created": started_at,
        "completed": datetime.now().isoformat(),
        "config": {
            "limit": args.limit,
            "seed": args.seed,
            "models": [m[0] for m in models_to_run],
            "tasks": [t[0] for t in tasks_to_run],
        },
        "summary": {
            "total": len(eval_runs),
            "successful": sum(1 for r in eval_runs if r["success"]),
            "failed": sum(1 for r in eval_runs if not r["success"]),
        },
        "runs": eval_runs,
    }
    
    # Write manifest
    manifest_path = RESULTS_DIR / manifest_filename
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    
    # Summary
    print(f"\n{'#'*60}")
    print(f"# Completed: {datetime.now().isoformat()}")
    print(f"# Successful: {manifest['summary']['successful']}/{manifest['summary']['total']}")
    print(f"# Manifest saved to: {manifest_path}")
    print(f"{'#'*60}")
    print(f"\nAnalyze results with:")
    print(f"  uv run python scripts/analyze_results.py --manifest {manifest_path}")


if __name__ == "__main__":
    main()
