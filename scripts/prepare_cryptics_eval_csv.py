#!/usr/bin/env python3
"""
Prepare the cryptics dataset for Inspect AI evaluation.

This script reads the raw cryptics clues CSV from the cryptics dataset
(https://github.com/eigenfoo/cryptics) and produces a clean CSV suitable
for evaluation with Inspect AI.

Usage:
    1. Download the full clues.csv from https://cryptics.georgeho.org
    2. Place it at data/raw_cryptics_clues.csv
    3. Run: python scripts/prepare_cryptics_eval_csv.py
    4. Output will be at data/cryptics_eval.csv
"""

import re
import pandas as pd
from pathlib import Path

# Input/output paths
RAW_PATH = Path("data/raw_cryptics_clues.csv")
OUT_PATH = Path("data/cryptics_eval.csv")


def canonicalize_answer(ans: str) -> str:
    """
    Canonicalize an answer for consistent scoring.
    
    - Convert to uppercase
    - Remove all non A-Z characters (spaces, hyphens, punctuation, etc.)
    
    Examples:
        "ice-cream" -> "ICECREAM"
        "Ice cream" -> "ICECREAM"
        "don't" -> "DONT"
    """
    if pd.isna(ans) or not isinstance(ans, str):
        return ""
    return re.sub(r"[^A-Z]", "", ans.upper())


def is_valid_answer(canonicalized: str) -> bool:
    """
    Check if a canonicalized answer is valid for evaluation.
    
    Returns True if the answer contains at least one letter.
    """
    return len(canonicalized) > 0


def main() -> None:
    """Main entry point for data preparation."""
    
    # Check that input file exists
    if not RAW_PATH.exists():
        print(f"Error: Raw data file not found at {RAW_PATH}")
        print("Please download the clues CSV from https://cryptics.georgeho.org")
        print(f"and place it at {RAW_PATH}")
        return
    
    print(f"Reading raw data from {RAW_PATH}...")
    df = pd.read_csv(RAW_PATH)
    print(f"Loaded {len(df):,} rows")
    
    # Basic sanity filter: drop rows with missing clue or answer
    initial_count = len(df)
    df = df.dropna(subset=["clue", "answer"])
    dropped_na = initial_count - len(df)
    if dropped_na > 0:
        print(f"Dropped {dropped_na:,} rows with missing clue or answer")
    
    # Canonicalize answers
    df["target"] = df["answer"].astype(str).map(canonicalize_answer)
    
    # Filter out invalid answers (empty after canonicalization)
    valid_mask = df["target"].map(is_valid_answer)
    invalid_count = (~valid_mask).sum()
    if invalid_count > 0:
        print(f"Dropping {invalid_count:,} rows with invalid answers (non-alphabetic)")
    df = df[valid_mask]
    
    # Set input column
    df["input"] = df["clue"].astype(str)
    
    # Select columns for output
    # Required columns for Inspect AI
    keep_cols = ["input", "target"]
    
    # Optional metadata columns (passthrough if present)
    metadata_cols = ["puzzle_date", "puzzle_name", "source", "source_url", "clue_number"]
    for col in metadata_cols:
        if col in df.columns:
            keep_cols.append(col)
    
    out = df[keep_cols].reset_index(drop=True)
    
    # Ensure output directory exists
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    out.to_csv(OUT_PATH, index=False, encoding="utf-8")
    
    print(f"\nSaved {len(out):,} evaluation samples to {OUT_PATH}")
    print(f"\nColumns in output: {list(out.columns)}")
    print(f"\nSample of data:")
    print(out.head(3).to_string())
    
    # Print some statistics
    print(f"\n--- Statistics ---")
    print(f"Total samples: {len(out):,}")
    print(f"Answer length distribution:")
    answer_lengths = out["target"].str.len()
    print(f"  Min: {answer_lengths.min()}")
    print(f"  Max: {answer_lengths.max()}")
    print(f"  Mean: {answer_lengths.mean():.1f}")
    print(f"  Median: {answer_lengths.median():.0f}")
    
    if "source" in out.columns:
        print(f"\nTop sources:")
        print(out["source"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
