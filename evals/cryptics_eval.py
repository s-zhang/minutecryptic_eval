"""
Inspect AI evaluation tasks for cryptic crossword clue solving.

This module defines tasks that evaluate how well language models can solve
cryptic crossword clues from the cryptics dataset.

Usage:
    # Run the main eval (limit samples during development)
    inspect eval evals/cryptics_eval.py --model openai/gpt-4.1 --limit 100

    # Run a specific task
    inspect eval evals/cryptics_eval.py@cryptics_full_clue --model openrouter/anthropic/claude-sonnet-4.5

    # View results
    inspect view
"""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from inspect_ai import Task, task
from inspect_ai.dataset import FieldSpec, Sample, csv_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import exact
from inspect_ai.solver import generate, system_message

# Path to the prepared evaluation CSV (relative to project root)
PROJECT_ROOT = Path(__file__).parent.parent
EVAL_CSV_PATH = str(PROJECT_ROOT / "data" / "cryptics_eval.csv")

# FieldSpec to map CSV columns including metadata
FIELD_SPEC = FieldSpec(
    input="input",
    target="target",
    metadata=["word_freq", "puzzle_date", "puzzle_name", "source", "source_url", "clue_number"],
)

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


def _make_config(reasoning_effort: str | None = None) -> GenerateConfig | None:
    """Create GenerateConfig if reasoning_effort is specified."""
    if reasoning_effort:
        return GenerateConfig(reasoning_effort=reasoning_effort)
    return None


@task
def cryptics_full_clue(reasoning_effort: str | None = None) -> Task:
    """
    Main evaluation task: solve cryptic clues given the full clue text.
    
    The model receives the complete cryptic clue and must output the answer
    in canonical form (uppercase, no spaces/hyphens).
    
    Args:
        reasoning_effort: Optional reasoning effort level for reasoning models
                         (e.g., "high", "medium", "low"). Pass via -T reasoning_effort=high
    """
    # shuffle=False for deterministic ordering
    # Use --sample-shuffle with inspect eval for reproducible random sampling
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        sample_fields=FIELD_SPEC,
        shuffle=False,
    )

    return Task(
        name="cryptics_full_clue",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
        config=_make_config(reasoning_effort),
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


def filter_by_word_frequency(min_freq: float, max_freq: float):
    """
    Create a filter function for word frequency.
    
    Word frequency is a proxy for difficulty:
    - High frequency (e.g., > 1e-4) = common words, likely easier
    - Low frequency (e.g., < 1e-6) = rare words, likely harder
    - Zero frequency = very obscure or compound words, hardest
    """
    def _filter(sample: Sample) -> bool:
        if sample.metadata and "word_freq" in sample.metadata:
            freq = float(sample.metadata["word_freq"])
            return min_freq <= freq <= max_freq
        return False
    return _filter


@task
def cryptics_short_answers(reasoning_effort: str | None = None) -> Task:
    """
    Evaluation task filtered to short answers (4-6 letters).
    
    Shorter answers may be easier or harder depending on the clue complexity.
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        sample_fields=FIELD_SPEC,
        shuffle=False,
    ).filter(filter_by_answer_length(4, 6))

    return Task(
        name="cryptics_short_answers",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
        config=_make_config(reasoning_effort),
    )


@task
def cryptics_medium_answers(reasoning_effort: str | None = None) -> Task:
    """
    Evaluation task filtered to medium-length answers (7-9 letters).
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        sample_fields=FIELD_SPEC,
        shuffle=False,
    ).filter(filter_by_answer_length(7, 9))

    return Task(
        name="cryptics_medium_answers",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
        config=_make_config(reasoning_effort),
    )


@task
def cryptics_long_answers(reasoning_effort: str | None = None) -> Task:
    """
    Evaluation task filtered to long answers (10+ letters).
    
    Longer answers often involve multi-word phrases or compound words.
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        sample_fields=FIELD_SPEC,
        shuffle=False,
    ).filter(filter_by_answer_length(10, 100))

    return Task(
        name="cryptics_long_answers",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
        config=_make_config(reasoning_effort),
    )


# =============================================================================
# Word frequency based tasks (proxy for difficulty)
# =============================================================================


@task
def cryptics_common_words(reasoning_effort: str | None = None) -> Task:
    """
    Evaluation task filtered to common/frequent words.
    
    Answers with high word frequency (> 1e-5) are typically everyday words
    that solvers are more likely to know.
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        sample_fields=FIELD_SPEC,
        shuffle=False,
    ).filter(filter_by_word_frequency(1e-5, 1.0))

    return Task(
        name="cryptics_common_words",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
        config=_make_config(reasoning_effort),
    )


@task
def cryptics_rare_words(reasoning_effort: str | None = None) -> Task:
    """
    Evaluation task filtered to rare/infrequent words.
    
    Answers with low word frequency (> 0 but < 1e-5) are less common
    and may require more specialized vocabulary.
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        sample_fields=FIELD_SPEC,
        shuffle=False,
    ).filter(filter_by_word_frequency(1e-9, 1e-5))

    return Task(
        name="cryptics_rare_words",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
        config=_make_config(reasoning_effort),
    )


@task
def cryptics_obscure_words(reasoning_effort: str | None = None) -> Task:
    """
    Evaluation task filtered to obscure/unknown words.
    
    Answers with zero word frequency are very obscure, archaic,
    proper nouns, or compound words not in the frequency dictionary.
    These are typically the hardest clues.
    """
    dataset = csv_dataset(
        csv_file=EVAL_CSV_PATH,
        sample_fields=FIELD_SPEC,
        shuffle=False,
    ).filter(filter_by_word_frequency(0.0, 0.0))

    return Task(
        name="cryptics_obscure_words",
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate(),
        ],
        scorer=exact(),
        config=_make_config(reasoning_effort),
    )
