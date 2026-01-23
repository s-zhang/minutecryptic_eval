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
    
    # Resume from a previous manifest (skip already passed runs)
    python scripts/run_model_comparison.py --resume results/comparison.json --models gemini
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Model configurations: (display_name, model_id, category, size_tier, task_args)
# OpenAI models use direct API (openai/), others use OpenRouter (openrouter/)
# task_args is an optional dict passed via -T to the task (e.g., reasoning_effort for GPT-5.2)
MODELS = [
    # Reasoning large
    ("GPT-5.2", "openai/gpt-5.2", "reasoning", "large", {"reasoning_effort": "high"}),
    ("Claude Opus 4.5", "openrouter/anthropic/claude-opus-4.5", "reasoning", "large", None),
    ("Gemini 3 Pro", "openrouter/google/gemini-3-pro-preview", "reasoning", "large", None),
    
    # Non-reasoning large
    ("GPT-4.1", "openai/gpt-4.1", "non-reasoning", "large", None),
    ("Claude Sonnet 4.5", "openrouter/anthropic/claude-sonnet-4.5", "non-reasoning", "large", None),
    ("Gemini 3 Flash", "openrouter/google/gemini-3-flash-preview", "non-reasoning", "large", None),
    
    # Small
    ("GPT-5 Nano", "openai/gpt-5-nano", "non-reasoning", "small", None),
    ("Claude Haiku 4.5", "openrouter/anthropic/claude-haiku-4.5", "non-reasoning", "small", None),
    ("Gemini 2.5 Flash Lite", "openrouter/google/gemini-2.5-flash-lite", "non-reasoning", "small", None),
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


def run_eval(model_id: str, task: str, limit: int, seed: int, task_args: dict | None = None) -> tuple[bool, Path | None]:
    """Run a single eval and return (success, eval_file_path)."""
    cmd = [
        "uv", "run", "inspect", "eval",
        f"evals/cryptics_eval.py@{task}",
        "--model", model_id,
        "--limit", str(limit),
        "--sample-shuffle", str(seed),
    ]
    
    # Add task-specific arguments (e.g., reasoning_effort=high for GPT-5.2)
    if task_args:
        for key, value in task_args.items():
            cmd.extend(["-T", f"{key}={value}"])
    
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


def load_manifest(manifest_path: Path) -> dict:
    """Load an existing manifest file."""
    with open(manifest_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_passed_runs(manifest: dict) -> set[tuple[str, str]]:
    """Get set of (model_id, task) tuples that already passed."""
    passed = set()
    for run in manifest.get("runs", []):
        if run.get("success") and run.get("eval_file"):
            # Check if eval file still exists
            eval_path = Path(run["eval_file"])
            if eval_path.exists():
                passed.add((run["model_id"], run["task"]))
    return passed


def write_manifest(
    manifest_path: Path,
    all_runs: list[dict],
    created_at: str,
    limit: int,
    seed: int,
) -> None:
    """Write the manifest file with current state."""
    manifest = {
        "created": created_at,
        "completed": datetime.now().isoformat(),
        "config": {
            "limit": limit,
            "seed": seed,
            "models": sorted(set(r["model_name"] for r in all_runs)),
            "tasks": sorted(set(r["task"] for r in all_runs)),
        },
        "summary": {
            "total": len(all_runs),
            "successful": sum(1 for r in all_runs if r["success"]),
            "failed": sum(1 for r in all_runs if not r["success"]),
        },
        "runs": all_runs,
    }
    
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Run model comparison evals")
    parser.add_argument("--limit", type=int, default=None,
                        help="Number of samples per eval (default: 100, or from resumed manifest)")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Specific models to run (by short name, e.g., 'gpt-5.2-pro claude-opus')")
    parser.add_argument("--tasks", nargs="+", default=None,
                        help="Specific tasks to run (e.g., 'cryptics_full_clue')")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without running")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for sample shuffling (default: 42, or from resumed manifest)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output manifest filename (default: auto-generated timestamp)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from a previous manifest file, skipping passed runs")
    args = parser.parse_args()
    
    # Load existing manifest if resuming
    existing_manifest = None
    passed_runs = set()
    existing_runs = []
    
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            print(f"Error: Manifest file not found: {resume_path}")
            sys.exit(1)
        
        existing_manifest = load_manifest(resume_path)
        passed_runs = get_passed_runs(existing_manifest)
        existing_runs = [r for r in existing_manifest.get("runs", []) 
                        if r.get("success") and r.get("eval_file") and Path(r["eval_file"]).exists()]
        
        print(f"Resuming from: {resume_path}")
        print(f"Found {len(passed_runs)} passed runs to skip")
        
        # Use config from existing manifest as defaults
        existing_config = existing_manifest.get("config", {})
        if args.limit is None:
            args.limit = existing_config.get("limit", 100)
        if args.seed is None:
            args.seed = existing_config.get("seed", 42)
    
    # Set defaults if not resuming and not specified
    if args.limit is None:
        args.limit = 100
    if args.seed is None:
        args.seed = 42
    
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
    
    # Calculate runs to execute (excluding passed runs)
    runs_to_execute = []
    for model_name, model_id, category, size, task_args in models_to_run:
        for task, difficulty in tasks_to_run:
            if (model_id, task) not in passed_runs:
                runs_to_execute.append((model_name, model_id, category, size, task_args, task, difficulty))
    
    # Generate output filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output:
        manifest_filename = args.output if args.output.endswith('.json') else f"{args.output}.json"
    elif args.resume:
        # Update the same manifest file when resuming
        manifest_filename = Path(args.resume).name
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
    if args.resume:
        print(f"# Resuming from: {args.resume}")
        print(f"# Skipping {len(passed_runs)} passed runs")
    print(f"# Runs to execute: {len(runs_to_execute)}")
    print(f"# Output: results/{manifest_filename}")
    print(f"{'#'*60}")
    
    if args.dry_run:
        print("\n[DRY RUN] Commands that would be executed:\n")
        for model_name, model_id, category, size, task_args, task, difficulty in runs_to_execute:
            task_args_str = " ".join(f"-T {k}={v}" for k, v in (task_args or {}).items())
            print(f"  uv run inspect eval evals/cryptics_eval.py@{task} "
                  f"--model {model_id} --limit {args.limit} --sample-shuffle {args.seed}"
                  f"{' ' + task_args_str if task_args_str else ''}")
        if passed_runs:
            print(f"\nSkipping {len(passed_runs)} already passed runs:")
            for model_id, task in sorted(passed_runs):
                print(f"  [SKIP] {model_id} on {task}")
        return
    
    if not runs_to_execute:
        print("\nNo new runs to execute. All requested model/task combinations already passed.")
        return
    
    # Ensure results directory exists
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Setup for incremental manifest writing
    manifest_path = RESULTS_DIR / manifest_filename
    created_at = existing_manifest.get("created") if existing_manifest else datetime.now().isoformat()
    all_runs = list(existing_runs)  # Start with existing runs
    new_runs = []
    
    # Run all combinations and save manifest after each run
    for i, (model_name, model_id, category, size, task_args, task, difficulty) in enumerate(runs_to_execute, 1):
        print(f"\n[{i}/{len(runs_to_execute)}]", end="")
        success, eval_file = run_eval(model_id, task, args.limit, args.seed, task_args)
        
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
        new_runs.append(run_info)
        all_runs.append(run_info)
        
        # Write manifest after each run for resilience
        write_manifest(manifest_path, all_runs, created_at, args.limit, args.seed)
        print(f"  -> Manifest updated: {manifest_path}")
    
    # Summary
    successful_new = sum(1 for r in new_runs if r["success"])
    successful_total = sum(1 for r in all_runs if r["success"])
    print(f"\n{'#'*60}")
    print(f"# Completed: {datetime.now().isoformat()}")
    print(f"# New runs: {len(new_runs)} ({successful_new} successful)")
    print(f"# Total runs in manifest: {successful_total}/{len(all_runs)}")
    print(f"# Manifest saved to: {manifest_path}")
    print(f"{'#'*60}")
    print(f"\nAnalyze results with:")
    print(f"  uv run python scripts/analyze_results.py --manifest {manifest_path}")


if __name__ == "__main__":
    main()
