# MinuteCryptic Eval

An [Inspect AI](https://inspect.aisi.org.uk/) evaluation for measuring how well language models can solve cryptic crossword clues, using the [cryptics dataset](https://github.com/eigenfoo/cryptics).

## Why Cryptic Crosswords?

Evaluating cryptic crosswords is a high-signal way to test whether an LLM can do *structured, rule-governed language reasoning* under adversarial ambiguity rather than merely producing fluent continuations. Both **Cryptonite** and the Guardian-based cryptic datasets were explicitly proposed as benchmarks because cryptic clues are naturally occurring, professionally authored, and require disambiguating multiple kinds of ambiguity (semantic, syntactic, phonetic) plus world knowledge ([Efrat et al., 2021](https://aclanthology.org/2021.emnlp-main.344/)). Recent work evaluating modern LLMs on these benchmarks still finds a substantial gap to strong human solvers, which is precisely why the task is useful as an eval: it stresses composition, search, and verification rather than memorization ([Kulshreshtha et al., 2024](https://arxiv.org/abs/2403.12094)).

What makes cryptics hard is that a single clue typically contains **two simultaneously valid readings**: a surface sentence meant to mislead, and a formal "cipher" consisting of a **definition** plus one or more **wordplay operations** (often chained) ([Rozner et al., 2021](https://arxiv.org/abs/2104.08620)). For a concrete example, consider:

> *"Actor we hear caught in upset crowd (6)"*

A solver must:
1. Recognize **"we hear"** as a *homophone indicator* (phonetic reasoning)
2. Treat **"upset"** as an *anagram indicator* applied to "crowd" or some substring (character-level manipulation)
3. Parse **"caught in"** as a *containment instruction* (structural composition)
4. Decide which segment is the **definition** ("Actor") versus wordplay
5. Enforce the **length constraint** (6 letters)

This combination of indicator detection, operation selection, multi-step composition, and constraint satisfaction is the core challenge emphasized in the benchmark papers ([Efrat et al., 2021](https://arxiv.org/abs/2103.01242)).

Some newer systems explicitly add *verification* of the proposed wordplay (generating codified reasoning steps or executable checks), treating cryptic solving as a test of whether the model can produce solutions that are not only plausible but *provably consistent with the clue's mechanics* ([Saha et al., 2024](https://openreview.net/forum?id=kBTgizDiCq)).

## Results Summary

Evaluation of 10 frontier models on 100 cryptic crossword clues (seed 123):

| Model | Category | Accuracy |
|-------|----------|----------|
| Gemini 3 Pro | Reasoning | **86.0%** |
| GPT-5.2 | Reasoning | 72.0% |
| GPT-5 Nano | Small | 50.0% |
| Gemini 3 Flash | Non-Reasoning | 49.0% |
| Claude Opus 4.5 | Reasoning | 35.0% |
| GPT-4.1 | Non-Reasoning | 31.0% |
| Claude Haiku 4.5 | Small | 10.0% |
| Gemini 2.5 Flash Lite | Small | 6.0% |
| Claude Sonnet 4.5 | Non-Reasoning | 5.0% |

### Key Findings

- **Reasoning models significantly outperform non-reasoning models** (68.8% vs 25.2% average accuracy)
- **Gemini 3 Pro achieves the best performance** at 86%, maintaining strong accuracy even on obscure words (77.8%)
- **Model size matters**: Large models average 51.4% vs 22.0% for small models
- **Difficulty scaling works as expected**: Easy (common words) 36.5% → Medium (rare) 36.2% → Hard (obscure) 19.8%
- **Claude models underperform** on this task compared to OpenAI and Google models

![Model Comparison Results](results/manual_comparison.png)

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for package management. OpenAI models use the OpenAI API directly, while Anthropic and Google models use [OpenRouter](https://openrouter.ai/).

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure environment

Copy the example environment file and add your API keys:

```bash
cp env.example .env
```

Edit `.env` and add your API keys:

```
# OpenAI API key (for GPT models) - get at https://platform.openai.com/api-keys
OPENAI_API_KEY=sk-your-openai-key-here

# OpenRouter API key (for Claude/Gemini) - get at https://openrouter.ai/keys
OPENROUTER_API_KEY=sk-or-your-openrouter-key-here
```

### 3. Prepare the dataset

1. Download the full `clues.csv` from [cryptics.georgeho.org](https://cryptics.georgeho.org)
2. Place it at `data/raw_cryptics_clues.csv`
3. Run the preprocessing script:

```bash
uv run python scripts/prepare_cryptics_eval_csv.py
```

This will create `data/cryptics_eval.csv` with canonicalized answers ready for evaluation.

## Running Evaluations

### Basic usage

```bash
# Run with GPT-4.1 (OpenAI direct)
uv run inspect eval evals/cryptics_eval.py --model openai/gpt-4.1 --limit 100

# Run with Claude Sonnet 4.5 (via OpenRouter)
uv run inspect eval evals/cryptics_eval.py --model openrouter/anthropic/claude-sonnet-4.5 --limit 100

# Run with Gemini 3 Flash (via OpenRouter)
uv run inspect eval evals/cryptics_eval.py --model openrouter/google/gemini-3-flash-preview --limit 100
```

### Available models

OpenAI models use `openai/` prefix (direct API). Anthropic and Google models use `openrouter/` prefix.

| Category | Model | Inspect AI model string |
|----------|-------|-------------------------|
| Reasoning Large | GPT-5.2 | `openai/gpt-5.2` |
| Reasoning Large | Claude Opus 4.5 | `openrouter/anthropic/claude-opus-4.5` |
| Reasoning Large | Gemini 3 Pro | `openrouter/google/gemini-3-pro-preview` |
| Non-Reasoning Large | GPT-4.1 | `openai/gpt-4.1` |
| Non-Reasoning Large | Claude Sonnet 4.5 | `openrouter/anthropic/claude-sonnet-4.5` |
| Non-Reasoning Large | Gemini 3 Flash | `openrouter/google/gemini-3-flash-preview` |
| Small | GPT-5 Nano | `openai/gpt-5-nano` |
| Small | Claude Haiku 4.5 | `openrouter/anthropic/claude-haiku-4.5` |
| Small | Gemini 2.5 Flash Lite | `openrouter/google/gemini-2.5-flash-lite` |

See [openrouter.ai/models](https://openrouter.ai/models) for additional models available via OpenRouter.

### Available tasks

The eval includes several task variants:

| Task | Description |
|------|-------------|
| `cryptics_full_clue` | Main task: solve cryptic clues (default) |
| `cryptics_short_answers` | Filtered to 4-6 letter answers |
| `cryptics_medium_answers` | Filtered to 7-9 letter answers |
| `cryptics_long_answers` | Filtered to 10+ letter answers |
| `cryptics_common_words` | Common words (high frequency, easier) |
| `cryptics_rare_words` | Rare words (low frequency, harder) |
| `cryptics_obscure_words` | Obscure/unknown words (zero frequency, hardest) |

Run a specific task:

```bash
uv run inspect eval evals/cryptics_eval.py@cryptics_short_answers --model openrouter/openai/gpt-4.1 --limit 100
```

### Viewing results

```bash
uv run inspect view
```

This opens an interactive viewer to explore evaluation results.

## Comparing Multiple Models

### Quick comparison

```bash
# Run on multiple models
uv run inspect eval evals/cryptics_eval.py \
  --model openrouter/openai/gpt-4.1 \
  --model openrouter/anthropic/claude-sonnet-4.5 \
  --limit 100

# View comparison
uv run inspect view
```

### Systematic model comparison

Run a full comparison matrix across models and difficulty levels:

```bash
# Preview what will run (dry run)
uv run python scripts/run_model_comparison.py --limit 100 --dry-run

# Run comparison with specific models
uv run python scripts/run_model_comparison.py --limit 100 --models gpt-5.2-pro claude-opus gemini-3-pro --seed 123

# Use a different seed (default: 42)
uv run python scripts/run_model_comparison.py --limit 100 --seed 123

# Resume from a previous manifest (skip already passed runs)
uv run python scripts/run_model_comparison.py --resume results/comparison.json

# Resume and add new models to an existing comparison
uv run python scripts/run_model_comparison.py --resume results/comparison.json --models gemini
```

**Note:** The `--seed` parameter (passed as `--sample-shuffle` to Inspect) shuffles samples with a fixed seed, ensuring all models are evaluated on the **exact same samples**, making comparisons fair.

**Resume functionality:** Use `--resume` to continue from a previous manifest. Already passed runs (with existing eval files) are skipped, and new runs are added to the manifest.

### Analyze and visualize results

After running evals, analyze the results using the manifest file:

```bash
# Analyze a comparison run
uv run python scripts/analyze_results.py --manifest results/comparison_20260121_123456.json

# Save plot to file
uv run python scripts/analyze_results.py --manifest results/comparison.json --output results/comparison.png

# Export raw data to CSV
uv run python scripts/analyze_results.py --manifest results/comparison.json --export-csv results/data.csv
```

The analysis compares:
- **Reasoning vs non-reasoning models** (e.g., GPT-5.2 Pro vs GPT-4.1)
- **Model sizes** (frontier vs small/fast models)
- **Difficulty levels** (common words → rare → obscure)

## Evaluation Details

### Scoring

The evaluation uses **exact match** scoring. Both the model output and ground truth answers are expected in canonical form:
- Uppercase letters only (A-Z)
- No spaces, hyphens, or punctuation
- Example: "ice cream" → `ICECREAM`

### System Prompt

The model is instructed to:
1. Output only the final answer
2. Use uppercase letters A-Z only
3. Remove spaces and hyphens from multi-word answers
4. Not include enumeration (e.g., "(6,4)") or explanations

## Data Source

The cryptics dataset is from [cryptics.georgeho.org](https://cryptics.georgeho.org), which aggregates cryptic crossword clues from various sources including The Times, The Guardian, and other publications.
