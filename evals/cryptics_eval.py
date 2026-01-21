"""
Inspect AI evaluation tasks for cryptic crossword clue solving.

This module defines tasks that evaluate how well language models can solve
cryptic crossword clues from the cryptics dataset.

Usage:
    # Run the main eval (limit samples during development)
    inspect eval evals/cryptics_eval.py --model openrouter/openai/gpt-4o --limit 100

    # Run a specific task
    inspect eval evals/cryptics_eval.py@cryptics_full_clue --model openrouter/openai/gpt-4o

    # View results
    inspect view
"""

from dotenv import load_dotenv

load_dotenv()

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, csv_dataset
from inspect_ai.scorer import exact
from inspect_ai.solver import generate, system_message

# System prompt instructing the model to output only the canonical answer
SYSTEM_MESSAGE = """\
You are an expert cryptic crossword solver.

You will be given a single cryptic clue from a newspaper crossword.

Your job is to output ONLY the final answer, with no explanation, no definition, and no extra text.

Formatting rules:
- Use only uppercase letters A–Z.
- Do NOT include enumeration like (6,4).
- Do NOT include punctuation.
- If the answer is multi-word or hyphenated, remove spaces and hyphens.
  For example, answer 'ice cream' or 'ice-cream' must be output as: ICECREAM.
"""

# Path to the prepared evaluation CSV
EVAL_CSV_PATH = "data/cryptics_eval.csv"


@task
def cryptics_full_clue() -> Task:
    """
    Main evaluation task: solve cryptic clues given the full clue text.
    
    The model receives the complete cryptic clue and must output the answer
    in canonical form (uppercase, no spaces/hyphens).
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        shuffle=True,
    )

    return Task(
        name="cryptics_full_clue",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
    )


# =============================================================================
# Optional extension tasks
# =============================================================================


def filter_by_answer_length(min_len: int, max_len: int):
    """Create a filter function for answer length."""
    def _filter(sample: Sample) -> bool:
        target = sample.target
        if isinstance(target, str):
            length = len(target)
            return min_len <= length <= max_len
        return False
    return _filter


def filter_by_source(source_name: str):
    """Create a filter function for puzzle source."""
    def _filter(sample: Sample) -> bool:
        if sample.metadata and "source" in sample.metadata:
            return source_name.lower() in sample.metadata["source"].lower()
        return False
    return _filter


@task
def cryptics_short_answers() -> Task:
    """
    Evaluation task filtered to short answers (4-6 letters).
    
    Shorter answers may be easier or harder depending on the clue complexity.
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        shuffle=True,
    ).filter(filter_by_answer_length(4, 6))

    return Task(
        name="cryptics_short_answers",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
    )


@task
def cryptics_medium_answers() -> Task:
    """
    Evaluation task filtered to medium-length answers (7-9 letters).
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        shuffle=True,
    ).filter(filter_by_answer_length(7, 9))

    return Task(
        name="cryptics_medium_answers",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
    )


@task
def cryptics_long_answers() -> Task:
    """
    Evaluation task filtered to long answers (10+ letters).
    
    Longer answers often involve multi-word phrases or compound words.
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        shuffle=True,
    ).filter(filter_by_answer_length(10, 100))

    return Task(
        name="cryptics_long_answers",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
    )


@task
def cryptics_times() -> Task:
    """
    Evaluation task filtered to clues from The Times.
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        shuffle=True,
    ).filter(filter_by_source("times"))

    return Task(
        name="cryptics_times",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
    )


@task
def cryptics_guardian() -> Task:
    """
    Evaluation task filtered to clues from The Guardian.
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        shuffle=True,
    ).filter(filter_by_source("guardian"))

    return Task(
        name="cryptics_guardian",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
    )
